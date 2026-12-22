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


def _duration_tables(col, ids, rows, q, codes, check_budget):
    """Cite an opening policy or agreement with a specifically named table entry."""
    from .verification import _codes, _normalize
    windows = {}
    if len(codes) != 1:
        return windows
    for cid in ids:
        check_budget()
        row = rows[cid]
        if row.kind != "table" or row.ordinal not in (1, 2) or len(row.text) > 1500:
            continue
        before = sorted((r for r in col.doc_chunks(around=cid, before=2, after=0)
                         if r.ordinal < row.ordinal and r.doc_key == row.doc_key
                         and (r.page_start, r.page_end) == (row.page_start, row.page_end)
                         and r.kind == "text"), key=lambda r: r.ordinal)
        if [r.ordinal for r in before] != list(range(row.ordinal)):
            continue
        title = before[0].context.partition(" > ")[2]
        intro = title + "\n" + before[0].text
        if len(intro) > 640 or _codes(_normalize(intro)) != codes:
            continue
        def identifiers(part):
            body = _normalize(part.text + " " + part.context.partition(" > ")[2])
            # An ordinal in prose (e.g. "60th day") is not a second policy.
            return _codes(re.sub(r"\b\d+(?:st|nd|rd|th)(?=\s+(?:day|month|year)\b)", "", body))
        if any(identifiers(r) - codes for r in before[1:] + [row]):
            continue
        lines = []
        for line in row.text.splitlines():
            label, sep, value = line.partition("|")
            label = _normalize(label).split("(")[0].strip()
            if not sep or not _DURATION_VALUE.search(value):
                continue
            if len(label.split()) >= 2 and re.search(r"(?<!\w)" + re.escape(label) + r"(?!\w)", q):
                lines.append(line)
            elif "grace period" in q and "grace period" in _normalize(value):
                lines.append(line)
        if lines and len(intro) + sum(len(line)+1 for line in lines) <= 1750:
            rows[cid] = replace(row, text="\n".join([intro.strip(), *lines]))
            windows[cid] = [before[0].id, cid]
    return windows


def passage_windows(col, ids, rows, query, check_budget, verified, *, parts=None):
    """Keep a short paragraph with adjacent evidence on the same source page."""
    from .verification import _codes, _field, _normalize
    q = _normalize(query[:1024])
    field = _field(query, q)
    if verified and field == "duration" and _codes(q):
        return _duration_tables(col, ids, rows, q, _codes(q), check_budget)
    if verified and (field in ("voltage", "temperature", "percentage", "frame_rate")
                     or (_codes(q) and field == "count")):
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
            if parts is not None:
                parts.update((r.id, r) for r in chosen)
            rows[cid] = replace(anchor, text="\n".join(r.text for r in chosen))
    return windows


def distinct_passages(ids, rows, windows, parts, opts, support=None):
    """Keep each piece of a source once. Never trim already checked evidence."""
    chosen, seen, counts = [], set(), Counter()
    for cid in ids:
        row = rows[cid]
        if opts.max_per_doc and counts[row.doc_key] >= opts.max_per_doc:
            continue
        group = windows.get(cid, [cid])
        if seen.issuperset(group) and not (support and cid in support):
            continue
        if not opts.verify and seen.intersection(group):
            # A covered anchor may still bring new adjacent paragraphs. Only
            # render a contiguous range that includes the actual ranked anchor.
            if cid in seen:
                continue
            start = end = group.index(cid)
            while start and group[start-1] not in seen:
                start -= 1
            while end + 1 < len(group) and group[end+1] not in seen:
                end += 1
            group = group[start:end+1]
            rows[cid] = replace(row, text="\n".join(parts[i].text for i in group))
            if len(group) == 1:
                windows.pop(cid, None)
            else:
                windows[cid] = group
        chosen.append(cid)
        seen.update(group)
        counts[row.doc_key] += 1
        if len(chosen) == opts.top_k:
            break
    return chosen


def rank_windows(query, ids, rows, scores, evidence, ranks, check_budget):
    """Resolve close scores using value proximity in the actual displayed text."""
    from .verification import _field, _normalize, _values, _GENERIC, _index_constraint
    from .text import stem
    q = _normalize(query[:1024])
    field = _field(query[:1024], q)
    if not field and _index_constraint(q):
        return ids
    terms = {stem(t) for t in tokens(q)[:64] if 2 < len(t) < 64 and not is_stop(t) and t not in _GENERIC}
    for cid in ids:
        check_budget()
        body = rows[cid].text[:1800]
        values = _values(field, body)[:6] if field else []
        near = 0
        for value in values:
            pos = body.find(value)
            if pos >= 0 and terms:
                fragment = _normalize(body[max(0, pos-100):pos+100])
                near = max(near, len(terms.intersection(stem(w) for w in tokens(fragment))) / len(terms))
        dense = ranks.get("dense", {}).get(cid)
        factor = 1 + (0.2 / (1 + dense) if dense is not None else 0)
        if values:
            factor += 0.5 * (1 + near)
        scores[cid] *= factor
        evidence.setdefault(cid, {})["window_multiplier"] = round(factor, 3)
    return sorted(ids, key=lambda cid: -scores[cid])


def rerank(query, ids, rows, scores, collection, check_budget, use_type, ranks=None):
    """Apply soft bonuses to authorized candidates. Never remove global matches."""
    from .verification import _field, _index_constraint, _labels, _normalize, _values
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
        labels = _labels(_normalize(body + " " + heading)) if label else []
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
    from .focus import refine, version_weights
    editions = version_weights(filenames, q)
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
        if key in editions:
            bonus = (1 + bonus) * editions[key] - 1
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
    refine(query, ids, rows, scores, evidence, check_budget)
    return evidence
