"""Conservative, local checks on retrieved passages. No model calls or index scans."""
import re
from functools import lru_cache

from .adaptive import _DURATION_QUERY, _DURATION_VALUE
from .concepts import _concept
from .bridge import answer_types
from .extract import extract_regex
from .text import fold, is_stop, stem, tokens


_CODE = re.compile(r"(?<![\w/-])\w+(?:[/-]\w+)+(?![\w/-])")
_WORD = re.compile(r"[^\W\d_]+")
_ORDINAL = re.compile(r"\b(first|premier|premiere|second|seconde|deuxieme|third|troisieme)\s+(\w+)")
_NUMBERS = {"first": 1, "premier": 1, "premiere": 1, "second": 2, "seconde": 2,
            "deuxieme": 2, "third": 3, "troisieme": 3}
_LABEL = re.compile(r"\b([a-z]{2,})\s+(?:n[°ºo]?\s*)?(\d+)\b(?![/-])")
_AR_LABEL = re.compile(r"\b(?:[وبفل]?ال|لل)?(حصه|قسم|فصل|ماده|صفحه)\s+(?:رقم\s*)?(\d+)\b(?![/-])")
_AR_NOUN = {"حصه": "lot", "قسم": "section", "فصل": "chapter", "ماده": "article", "صفحه": "page"}
_PERCENT = re.compile(r"\b(?:percentage|percent|pourcentage|نسبه|النسبه)\b|%")
_TIME = re.compile(r"\b(?:what time|quelle heure|اي ساعه)\b")
_CLOCK = re.compile(r"\b(?:[01]?\d|2[0-3])\s*(?:h(?:eures?)?\b|:\s*[0-5]\d|am\b|pm\b)", re.I)
_COUNT = re.compile(r"\b(?:how many|combien de|combien d'|كم عدد)\b")
_INTERVAL = re.compile(r"\b(?:interval|intervalle|how often|كل كم)\b")
_MEASUREMENTS = {
    "voltage": (re.compile(r"\b(?:voltage|tension|الجهد)\b"),
                re.compile(r"(?<!\w)[+-]?\d+(?:[.,]\d+)?\s*(?:[km]?v|volts?|فولت)\b", re.I)),
    "temperature": (re.compile(r"\b(?:temperature|الحراره)\b"),
                    re.compile(r"[+-]?\d+(?:[.,]\d+)?\s*(?:°\s*[cf]|celsius|fahrenheit)\b", re.I)),
}
_GENERIC = frozenset("many much have has does years experience people worked building achieve "
                     "possede candidat concerne concernes لديه يبلغ لكل".split())


def _normalize(s):
    return fold(s).replace("_", " ").replace("‑", "-").replace("–", "-").replace("°", " ")


def _codes(s):
    return {x for x in _CODE.findall(s) if any(c.isdigit() for c in x)} | {
        w for w in tokens(s) if len(w) >= 4 and any(c.isalpha() for c in w)
        and sum(c.isdigit() for c in w) >= 2}


def _names(query):
    # Consecutive capitalized words after a question lead, plus explicit acronyms.
    names = set()
    previous = None
    for i, word in enumerate(_WORD.findall(query)):
        if len(word) < 2 or is_stop(word):
            previous = None
            continue
        if word.isupper() and len(word) >= 3:
            names.add(fold(word))
        current = fold(word) if word.istitle() and i > 0 else None
        if previous and current:
            names.update((previous, current))
        previous = current
    return names


def _labels(text):
    """Normalized numbered references may cross languages between query and source."""
    labels = _LABEL.findall(text)
    labels.extend(re.findall(r"\b([a-z]{3,})\s+(?:de|du|des)\s+[a-z]{3,}\s+n[ºo]?\s*(\d+)\b(?![/-])", text))
    labels.extend((_AR_NOUN[word], number) for word, number in _AR_LABEL.findall(text))
    return labels


def _index_constraint(q):
    """Bind an ordinal to its noun, e.g. 'second section' to 'section 2'."""
    match = _ORDINAL.search(q)
    if match and match[2] not in {"verification", "time", "fois", "attempt", "meilleur", "best"}:
        return match[2], str(_NUMBERS[match[1]])
    for label, number in _labels(q):
        if len(number) < 4 and not is_stop(label) and label not in {"du", "de", "on", "in", "le", "the"}:
            return label, number
    return None


def _field(query, q):
    # In "what percentage of orders arrive by phone", phone is a channel.
    if re.search(r"\b(?:(?:what|which) (?:share|percentage|proportion) of|"
                 r"quel(?:le)? (?:part|pourcentage|proportion) (?:du|de|des)|ما نسبه)\b", q):
        return "percentage"
    if re.search(r"\b(?:e[- ]?mail|courriel|البريد الالكتروني)\b", q):
        return "email"
    if re.search(r"\b(?:phone|telephone|هاتف|الهاتف|numero de portable)\b", q):
        return "telephone"
    if _PERCENT.search(q):
        return "percentage"
    if _TIME.search(q):
        return "clock"
    if _DURATION_QUERY.search(query) or _INTERVAL.search(q):
        return "duration"
    for field, (cue, _) in _MEASUREMENTS.items():
        if cue.search(q):
            return field
    if "frame rate" in q:
        return "frame_rate"
    if "كم يبلغ" in q:
        return "montant"
    types = answer_types(query)
    for typ in ("email", "iban", "montant", "date", "telephone"):
        if typ in types:
            return typ
    if _COUNT.search(q):
        return "count"
    return None


def _values(field, text):
    if field == "iban":
        # Join a PDF line wrap only inside an explicitly labelled account,
        # with complete four-character groups before the break.
        text = re.sub(r"(\bIBAN[ :]+[A-Z]{2}\d{2}(?: +[A-Z0-9]{4}){1,6})[ \t]*\r?\n[ \t]*"
                      r"(?=\d{4}\b)", r"\1 ", text)
    if field == "montant":
        amounts = [e.label for e in extract_regex(text, through=field) if e.type == field]
        if not amounts and re.search(r"(?i)\b(?:fee|price|allowance|stipend|montant|indemnite|allocation|tarif|forfait|prix|cost|total|payable)\b", fold(text)):
            # Locally defined currency codes can be absent from the entity lexicon.
            amounts = re.findall(r"\b[A-Z]{3}\s+\d[\d,.]{0,18}\b|\b\d[\d,.]{0,18}\s+[A-Z]{3}\b", text)
        return amounts or re.findall(r"(?:\b(?:USD|EUR|MAD|DH|DHS|AED|DZD|GBP)\b|[$€£])\s*\d[\d ,.]{0,24}"
                                     r"|\d[\d ,.]{0,24}\s*(?:[$€£]|(?:USD|EUR|MAD|DH|DHS|AED|DZD|GBP|درهم|دينار|ريال)ا?\b)", text, re.I)
    if field == "telephone" and re.search(r"\b(?:ext(?:ension)?|poste)\b", text, re.I):
        return re.findall(r"\b(?:ext(?:ension)?|poste)\.?\s*[:#]?\s*\d{2,6}\b", text, re.I) or [
            e.label for e in extract_regex(text, through=field) if e.type == field]
    if field in _MEASUREMENTS:
        return _MEASUREMENTS[field][1].findall(text)
    if field == "percentage":
        return re.findall(r"\d+(?:[.,]\d+)?\s*[%٪]", text)
    if field == "duration":
        return _DURATION_VALUE.findall(text)
    if field == "clock":
        return _CLOCK.findall(text)
    if field == "frame_rate":
        return re.findall(r"\d+\s*(?:fps|frames per second|images par seconde)\b", text, re.I)
    if field == "count":
        clean = re.sub(r"\+?\d[\d .()-]{6,}\d", " ", text)
        return re.findall(r"\b(?!19\d\d\b|20\d\d\b)\d+\b", clean)
    return [e.label for e in extract_regex(text, through=field) if e.type == field]


def _duration_values(query, text, values):
    """Separate a labelled duration from other fields, e.g. experience prerequisites."""
    if len(values) < 2:
        return values
    if "grace period" in query and len(values) == 2:
        # A component inside a total term is not an alternative duration.
        match = re.search(re.escape(values[0]) + r",?\s+including (?:a )?grace period of\s+"
                          + re.escape(values[1]) + r"\b", text, re.I)
        if match:
            return values[1:]
    # Exclude a separately labelled prerequisite only when the requested unit
    # is explicit. An alternative duration in ordinary prose must still conflict.
    if not re.search(r"(?im)^\s*(?:duration|duree)\s*[:|]", fold(text)):
        return values
    units = re.findall(r"\b(minutes?|hours?|days?|weeks?|months?|years?|jours?|heures?|semaines?|mois|ans?)\b", query)
    if len(set(units)) == 1:
        body = re.sub(r"(?im)^\s*(?:prerequisites?|prérequis)\s*:[^\n]*", "", text)
        if body != text:
            remaining = _DURATION_VALUE.findall(body)
            if any(fold(v).rstrip("s").endswith(units[0].rstrip("s")) for v in remaining):
                return remaining
    return values


@lru_cache(maxsize=8192)
def _meaning(word):
    concept = _concept(word) if 2 < len(word) < 48 else None
    return concept if concept and not concept.startswith("_") else None


def abstain(reason, checked=0):
    return {"decision": "abstain", "confidence": "low", "reason": reason, "checked": checked}


def _linked_contact(row, links, field, terms, names, codes, constraint):
    """Require the same multiword identity in the source and on the contact's own line."""
    if field not in ("email", "telephone", "iban"):
        return None
    for source, label, used in links:
        if source.doc_key == row.doc_key or len(source.text) > 1800:
            continue
        identity = {w for w in tokens(_normalize(label)) if len(w) > 1}
        body = _normalize(source.text)
        words = set(tokens(body))
        if len(identity) < 2 or not identity <= words or not names <= words or not codes <= _codes(body):
            continue
        if constraint:
            labels = {ref for ref in _labels(body) if ref[0] == constraint[0]}
            if constraint not in labels:
                continue
            if len(labels) > 1 or "|" in body:
                # A second award may share a table with the requested one.
                if not any(identity <= set(tokens(line)) and
                           {ref for ref in _labels(line) if ref[0] == constraint[0]} == {constraint}
                           for line in body.splitlines()):
                    continue
        shared = terms & words
        if not shared or max(len(used), len(shared)) < 2:
            continue
        for line in row.text.splitlines():
            if identity <= set(tokens(_normalize(line))) and _values(field, line):
                return dict(doc_key=source.doc_key, doc_name=source.doc_name, chunk_id=source.id,
                            text=source.text, via=label, contact_line=line)


def verify(query, ids, rows, check_budget, ranks=None, leads=None, links=None):
    """Accept only same-passage matches. The labels describe retrieval, not truth."""
    if len(query) > 1024:
        return [], abstain("query_too_long")
    if not ids:
        return [], abstain("no_candidates")
    q = _normalize(query)
    codes = _codes(q)
    names = _names(query)
    names.difference_update({"iban", "vat", "tva", "ttc", "usd", "eur", "mad", "mr", "mrs", "mme"})
    terms = {w for w in tokens(q) if len(w) > 1 and not is_stop(w)} - _GENERIC
    constraint = _index_constraint(q)
    field = _field(query, q)
    if field in ("telephone", "email", "iban"):
        # A person's name alone cannot support a different affiliation.
        names.update(fold(w) for w in re.findall(
            r"\b(?:at|chez)\s+([^\W\d_]{3,})", query, re.I) if not is_stop(w))
    if not (terms or codes):
        return [], abstain("no_specific_terms")
    accepted = []
    support = {}
    literal_coverage = {}
    checked_values = set()
    reason = "missing_anchor"
    subject = names | {word for code in codes for word in tokens(code)}
    detail = terms - subject
    concepts = {t: concept for t in detail if (concept := _meaning(t))}
    # A title or heading may identify the document, but the value must be in
    # the returned text. Keep exact identifiers independent of fuzzy matching.
    for cid in ids:
        check_budget()
        row = rows[cid]
        # Check the full returned passage or reject it. Never verify a truncated prefix.
        if len(row.text) > 4096:
            continue
        body = _normalize(row.text)
        scope = _normalize(row.doc_name[:256].rsplit(".", 1)[0] + " " + row.context[:512])
        words = set(tokens(body))
        lead = _normalize(leads.get(row.doc_key, "")) if leads else ""
        all_words = words.union(tokens(scope))
        doc_words = all_words.union(tokens(lead))
        found = _codes(body) | _codes(scope)
        if links and cid in links:
            link = _linked_contact(row, links[cid], field, terms, names, codes, constraint)
            if link:
                support[cid] = link
                accepted.append((cid, len(terms & set(tokens(_normalize(link["text"])))) / max(1, len(terms)), 1, False))
                continue
        if not names.issubset(doc_words) or not all(
            code in found or (re.fullmatch(r"\d+/\d{4}", code) and
                              any(f.startswith(code + "/") for f in found)) for code in codes
        ):
            continue
        labels = _labels(body + " " + scope)
        if constraint and constraint not in labels and not any(
                _NUMBERS[ordinal] == int(constraint[1]) and noun == constraint[0]
                for ordinal, noun in _ORDINAL.findall(body + " " + scope)):
            continue
        if reason == "missing_anchor":
            reason = "weak_overlap"
        overlap = terms & doc_words
        literal_coverage[cid] = len(overlap) / max(1, len(terms))
        # Exact names and identifiers have already passed their independent checks.
        agreement = bool(ranks and all(ranks.get(k, {}).get(cid, 100) < 10 for k in ("bm25", "dense")))
        if len(overlap) < len(terms):
            stems = {stem(t) for t in words if 2 < len(t) < 64}
            inflected = {t for t in terms if 2 < len(t) < 64 and stem(t) in stems}
            overlap.update(inflected)
            words.update(inflected)
        if concepts and ranks and ranks.get("dense", {}).get(cid, 100) < 6:
            meanings = {_meaning(w) for w in words}
            translated = {w for w, concept in concepts.items() if concept in meanings}
            words.update(translated)
            overlap.update(translated)
        coverage = len(overlap) / max(len(terms), 1)
        semantic = bool(ranks and ranks.get("dense", {}).get(cid, 100) < 4 and len(terms) >= 4)
        threshold = 0.10 if semantic else 0.15 if agreement or (field and names) else 0.35
        if not codes and (coverage < threshold or len(overlap) < min(1 if semantic else 2, len(terms))):
            continue
        local_anchor = bool(codes or (names and names.issubset(all_words)))
        if not (terms & words or (field and local_anchor) or (semantic and overlap & all_words) or
                (semantic and field and len(overlap) >= 2 and names) or
                (agreement and field and overlap & all_words)):
            continue
        values = _values(field, row.text) if field else []
        if field in ("email", "telephone", "iban") and names and "|" in row.text:
            # A directory heading can identify the file, but a different
            # person's contact on a neighbouring row is not corroboration.
            named = [line for line in row.text.splitlines() if "|" in line
                     and names <= set(tokens(_normalize(line)))]
            if named or row.kind == "table":
                values = [v for line in named for v in _values(field, line)]
        if field == "duration":
            values = _duration_values(q, row.text, values)
        if field and not values:
            reason = "missing_value"
            continue
        # Avoid accepting an identifier alone for an unrelated property.
        needs_detail = not field or (field == "count" and "many" not in q.split())
        if subject and detail and needs_detail and not detail & words:
            continue
        if codes and (field in _MEASUREMENTS or field in ("duration", "percentage", "frame_rate")):
            if field in _MEASUREMENTS:
                # Different device families may use entirely different prefixes.
                devices = {c for c in _codes(body) if any(ch.isalpha() for ch in c)}
                if devices - codes:
                    return [], abstain("ambiguous_identifier", len(ids))
            # A value elsewhere in a mixed-device table is unsafe to attribute.
            if any(c not in codes and c.split("-")[0] in subject and "-" in c for c in found):
                return [], abstain("ambiguous_identifier", len(ids))
            checked_values.update(re.sub(r"\s+", "", fold(v)) for v in values)
        accepted.append((cid, coverage, len(set(values)), names.issubset(all_words)))
    if len(checked_values) > 1:
        return [], abstain("conflicting_values", len(ids))
    if not accepted:
        return [], abstain(reason, len(ids))
    # Avoid mixing a generic value from a different file into a specific
    # lookup when a passage matches nearly all of the requested details.
    if field and len(terms) >= 4 and max(item[1] for item in accepted) >= 0.85:
        best = max(accepted, key=lambda item: item[1])[0]
        accepted = [item for item in accepted if item[1] >= 0.5 and (
            rows[item[0]].doc_key == rows[best].doc_key or item[0] in support
            or literal_coverage.get(best, 0) < 1 or literal_coverage[item[0]] >= 0.5)]
    strong = bool((codes or names) and field and accepted[0][1] >= 0.6
                  and accepted[0][2] == 1 and accepted[0][3] and len(accepted) == 1)
    return [item[0] for item in accepted], {
        "decision": "supported", "confidence": "high" if strong else
        ("low" if accepted[0][1] < 0.3 or accepted[0][0] in support else "moderate"),
        **({"sources": support} if support else {}),
        "reason": "matching_passage", "checked": len(ids), "field": field,
        "matched_ids": sorted(codes), "term_coverage": round(accepted[0][1], 3)}
