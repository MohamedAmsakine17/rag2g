"""Query-local reranking. No persistent state, model inference or whole-index scans."""
from collections import Counter, defaultdict
from dataclasses import replace
import re

from .bridge import answer_types
from .text import fold, is_stop, tokens


_DURATION_QUERY = re.compile(
    r"\b(?:how long|how many (?:working )?(?:minutes|hours|days|weeks|months|years)|"
    r"combien (?:de temps|de jours|d['’]heures)|d[ée]lai|dur[ée]e|المهلة|المدة|كم يوما|كم ساعة)\b", re.I)
_DURATION_VALUE = re.compile(
    r"\b\d+\s*(?:minutes?|hours?|days?|weeks?|months?|years?|heures?|jours?|semaines?|mois|ans?|"
    r"دقيقة|دقائق|ساعة|ساعات|يوم[ًا]*|أيام|أسابيع|أشهر|سنوات)\b", re.I)


_ID = re.compile(r"\b[\w]+(?:[./-][\w]+)+\b")
_VALUE = re.compile(r"\b\d+(?:[.,\s]\d{2,3})+\b|\b\d+\s*%")
_DETAIL = re.compile(
    r"\b(?:how to|why|explain|steps|procedure|requirements|compare|comment|pourquoi|"
    r"expliquer|etapes|conditions|comparer|كيف|لماذا|اشرح|قارن)\b")


def _identifiers(text):
    # Exclude plain dates, initials, decimals and ordinary hyphenated prose.
    return {v for v in _ID.findall(text) if len(v) >= 4 and
            any(c.isdigit() for c in v) and any(c.isalpha() for c in v)}


def passage_windows(col, ids, rows, query, check_budget, verified):
    """Keep a short paragraph with adjacent evidence on the same source page."""
    from .verification import _codes, _field, _normalize
    q = _normalize(query[:1024])
    field = _field(query, q)
    if verified and (field in ("voltage", "temperature", "percentage", "frame_rate")
                     or (_codes(q) and field in ("duration", "count"))):
        return {}
    windows = {}
    emitted = set()
    for cid in ids:
        check_budget()
        anchor = rows[cid]
        if anchor.kind not in ("text", "table") or len(anchor.text) > 1150 or anchor.document_chunks < 2:
            continue
        nearby = col.doc_chunks(around=cid, before=2, after=2)
        ordered = {r.ordinal: r for r in nearby if r.doc_key == anchor.doc_key and
                   (r.page_start, r.page_end) == (anchor.page_start, anchor.page_end)}
        if ordered.get(anchor.ordinal) != anchor:
            continue
        chosen = [anchor]
        length = len(anchor.text)
        for offset in (1, -1, 2, -2):
            side = -1 if offset > 0 else 0
            r = ordered.get(anchor.ordinal + offset)
            if not r or abs(r.ordinal - chosen[side].ordinal) != 1:
                continue
            if length + len(r.text) + 1 > 1750 or (chosen[side].kind == "table" and r.kind == "table"):
                continue
            if r.kind not in ("text", "table") or (verified and field in ("email", "telephone") and
                                                   "table" in (anchor.kind, r.kind)):
                continue
            chosen.insert(len(chosen) if offset > 0 else 0, r)
            length += len(r.text) + 1
        if len(chosen) > 1:
            key = tuple(r.id for r in chosen)
            if key in emitted:
                continue
            emitted.add(key)
            windows[cid] = list(key)
            rows[cid] = replace(anchor, text="\n".join(r.text for r in chosen))
    return windows


def rerank(query, ids, rows, scores, collection, check_budget, use_type, ranks=None):
    """Apply soft bonuses to authorized candidates. Never remove global matches."""
    from .verification import _field, _index_constraint, _LABEL, _normalize, _values
    q = fold(query[:1024])
    label = _index_constraint(_normalize(query[:1024]))
    field = _field(query[:1024], q) if use_type else None
    symbol = q.strip() if re.fullmatch(r"\w+(?:\.\w+)+", q.strip()) else ""
    terms = {t for t in tokens(q.replace("_", " "))[:64] if len(t) >= 2 and not is_stop(t)}
    refs = _identifiers(q)
    duration = use_type and _DURATION_QUERY.search(query[:1024])
    wanted = answer_types(query[:1024]) if use_type and not duration else set()
    if not terms and not refs:
        return {}
    types = collection.chunk_entity_types(ids) if wanted else {}
    detailed = _DETAIL.search(q)
    # Use candidate documents as the local population. Repeated chunks from a
    # long file must not make its distinguishing terms look common.
    docs = defaultdict(set)
    passages = {}
    groups = defaultdict(set)
    doc_refs = defaultdict(set)
    leads = collection.document_leads(list(dict.fromkeys(rows[cid].doc_key for cid in ids)))
    identities = {}
    filenames = {}
    for i, cid in enumerate(ids):
        if i % 8 == 0:
            check_budget()
        row = rows[cid]
        key = row.doc_key
        if key not in docs:
            name = fold(row.doc_name[:256])
            filenames[key] = name
            lead = fold(leads.get(key, ""))
            identities[key] = terms.intersection(tokens(lead))
            docs[key].update(terms.intersection(tokens(name.replace("_", " "))))
            for ref in _identifiers(name.rsplit(".", 1)[0]):
                groups[ref].add(key)
                doc_refs[key].add(ref)
        body = fold(row.text[:1800])
        heading = fold(row.context[:384])
        matched = terms.intersection(tokens(body))
        docs[key].update(matched)
        docs[key].update(terms.intersection(tokens(heading)))
        exact = bool(refs and refs.intersection(_identifiers(body + " " + heading)))
        labels = _LABEL.findall(_normalize(body + " " + heading)) if label else []
        numbered = label in labels
        wrong = not numbered and any(item == label[0] for item, _ in labels)
        exact_heading = bool(symbol and re.search(r"(?<![\w.])" + re.escape(symbol) + r"(?![\w.])", heading))
        has_field = bool(field and (field in types.get(cid, ()) if field in wanted else
                                    _values(field, row.text[:1800])))
        passages[cid] = (matched, exact, bool(_VALUE.search(body)), bool(duration and _DURATION_VALUE.search(body)),
                         numbered, wrong, exact_heading, has_field)

    freq = Counter(t for k, words in docs.items() for t in words | identities[k])
    weights = {t: 1 / count for t, count in freq.items()}
    total = sum(weights.values()) or 1

    def coverage(words):
        return sum(weights[t] for t in sorted(words)) / total

    relevance = {key: coverage(words) for key, words in docs.items()}
    # Only compare years within a family of otherwise equivalent filenames.
    families = defaultdict(set)
    versions = {}
    for key, name in filenames.items():
        name = re.sub(r"^[a-z]{1,3}\d+[_ -]+", "", name)
        year = re.search(r"(?<!\d)(?:19|20)\d{2}(?!\d)", name)
        if year:
            family = name[:year.start()] + name[year.end():]
            families[family].add(year[0])
            versions[key] = (family, year[0])
    current = re.search(r"\b(current|currently|latest|en vigueur|actuellement|الحالي|الحالية)\b", q)
    requested = set(re.findall(r"\b(?:19|20)\d{2}\b", q))
    # Only share topical support within small sets of files with a common ID.
    support = {ref: max(relevance[k] for k in members)
               for ref, members in groups.items() if 1 < len(members) <= 8}
    evidence = {}
    for cid in ids:
        row = rows[cid]
        key = row.doc_key
        words, exact, value, has_duration, numbered, wrong, exact_heading, has_field = passages[cid]
        local = coverage(words)
        doc = relevance[key]
        related = max((support.get(ref, 0) for ref in doc_refs[key]), default=0)
        typed = has_duration or bool(wanted.intersection(types.get(cid, ())))
        # A compact factual source can answer a lookup even when the heading
        # and value are in different chunks. Do not favor it for procedures.
        compact = bool(not detailed and 0 < row.document_chunks <= 6 and
                       (value or typed) and (doc > 0 or exact))
        bonus = (0.30 * local + 0.30 * doc + 0.12 * max(0, related - doc)
                 + 0.75 * exact + 1.0 * typed + 0.60 * compact)
        lead = coverage(identities[key])
        bonus += 0.35 * lead + 1.25 * numbered + 2.0 * exact_heading + 0.85 * has_field
        if key in versions:
            family, year = versions[key]
            years = families[family]
            target = years & requested if requested else ({max(years)} if current else set())
            if len(years) > 1 and len(target) == 1:
                bonus += (1 + bonus) * (0.5 if year in target else -0.35)
        if wrong:
            bonus = (1 + bonus) * 0.35 - 1
        if ranks and "dense" in ranks and "bm25" in ranks:
            # Break close ties using independent keyword and vector positions.
            strength = sum(1 / (1 + ranks[k][cid]) for k in ("dense", "bm25") if cid in ranks[k])
            bonus += 0.1 * strength * (1 + bonus)
        if ranks and field in ("email", "telephone", "iban") and has_field:
            hop = ranks.get("bridge", {}).get(cid)
            if hop is not None and hop < 3:
                bonus += (1 + bonus) * 3 / (1 + hop)
        if bonus and scores[cid] > 0:
            scores[cid] *= 1 + bonus
            evidence[cid] = dict(term_coverage=round(local, 3), document_coverage=round(doc, 3),
                                 lead_coverage=round(lead, 3), numbered_match=numbered,
                                 numbered_mismatch=wrong, exact_heading=exact_heading, field_match=has_field,
                                 related_support=related > doc, exact_id=exact, answer_type=typed,
                                 compact_source=compact, multiplier=round(1 + bonus, 3))
    return evidence
