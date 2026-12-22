"""Bounded supplementary keyword probes and source-aware evidence scoring."""
from functools import lru_cache
import re

from .text import fold, fts_query, is_stop, tokens

_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_REV = re.compile(r"(?<![a-z0-9])(?:rev(?:ision)?|v(?:ersion)?|edition)[ ._-]*(\d{1,5}(?:\.\d{1,5}){0,3})(?!\d)")
_DATE = re.compile(r"(?<!\d)((?:19|20)\d\d)[-_.](0?[1-9]|1[012])[-_.](0?[1-9]|[12]\d|3[01])(?!\d)")
_PAIR = re.compile(r"\b(compare|comparison|versus|vs|between|change|difference|comparer|entre|deux|قارن|بين)\b")
_MODEL = re.compile(r"\b[a-z]{2,}[-_]?\d{2,}[a-z]*\b")
_QUOTE = re.compile(r'["«“]([^"»”]{3,100})["»”]')
_PERIOD = re.compile(r"(?:19|20)\d\d\s*[-/–]\s*(?:\d{4}|\d{2})\b")


def revision(name):
    """Return a sortable edition and family without merging unrelated stems."""
    name = fold(name).rsplit(".", 1)[0]
    for kind, pattern in (("revision", _REV), ("date", _DATE), ("year", _YEAR)):
        m = pattern.search(name)
        if m:
            numbers = m[1].split(".") if kind == "revision" else m.groups() or [m[0]]
            stem = name[:m.start()] + name[m.end():]
            if kind == "year":
                # A short year may be repeated in an archive prefix.
                stem = re.sub(r"^([a-z]+)" + m[0][-2:] + "_", r"\1_", stem)
            return (kind, stem), tuple(map(int, numbers))
    return None


def version_weights(names, query):
    groups = {}
    for key, name in names.items():
        parsed = revision(name)
        if parsed:
            family, value = parsed
            groups.setdefault(family, {})[key] = value
    out = {}
    for (kind, _), group in groups.items():
        if len(set(group.values())) < 2:
            continue
        if kind == "revision":
            requested = {tuple(map(int, m.split("."))) for m in _REV.findall(query)}
        elif kind == "date":
            requested = {tuple(map(int, m)) for m in _DATE.findall(query)}
        else:
            requested = {(int(y),) for y in _YEAR.findall(query)}
        if not requested and re.search(r"\b(current|currently|latest|newest|recent|derniere?|en vigueur|actuellement|الحالي|الحاليه|احدث)\b", query):
            requested = {max(group.values())}
        if len(requested) == 1 and requested.intersection(group.values()):
            out.update({key: 1.6 if v in requested else .55 for key, v in group.items()})
    return out


# Domain phrases supplement the existing multilingual concept dictionary.
_FR = {
    "الضمان المؤقت": "cautionnement provisoire caution provisoire",
    "الضمان النهائي": "cautionnement definitif",
    "مدة الضمان": "delai garantie",
    "الحد الاقصى": "maximum max",
    "الحد الادنى": "minimum min",
    "الاعلان": "avis", "الفرنسي": "francais", "الفرنسيين": "francais",
    "الضمانين المؤقتين": "cautionnement provisoire caution provisoire",
    "خزينة العامة": "tresorerie generale TGR",
    "بنك المغرب": "bank al maghrib BKAM", "عمران": "omrane",
    "نظام الاستشارة": "reglement consultation RC",
    "دفتر الشروط الخاصة": "cahier prescriptions speciales CPS",
    "ملتزمين": "engages", "عروضهم": "offres", "المنافسون": "concurrents",
    "البرمجيات": "logiciels", "الخارجية": "affaires etrangeres",
    "درجة الحرارة": "temperature", "استهلاك الطاقة": "consommation energie",
    "تاريخ النشر": "date publication", "رقم الاصدار": "version",
    "الضرائب": "taxes TTC", "التكلفة": "cout", "التقديرية": "estimation",
}


@lru_cache(maxsize=1)
def _french():
    from .concepts import LEXICON
    return {c[0]: c[2].split(",")[0] for line in LEXICON.read_text(encoding="utf8").splitlines()
            if len(c := line.split("\t")) >= 4 and c[2] and not c[0].startswith("_")}


def translate(q):
    if not re.search("[ء-ي]", q):
        return ""
    from .concepts import _concept
    words = [v for k, v in _FR.items() if fold(k) in q]
    for t in tokens(q)[:40]:
        if t.isascii():
            words.append(t)
        elif len(t) >= 3 and not is_stop(t):
            words.append(_french().get(_concept(t), ""))
    return " ".join(dict.fromkeys(" ".join(words).split()))[:320]


def _sides(q):
    models = list(dict.fromkeys(_MODEL.findall(q)))
    dates = [m[0] for m in _DATE.finditer(q)]
    years = _YEAR.findall(_PERIOD.sub("", q))
    revisions = [m[0] for m in _REV.finditer(q)]
    if _PAIR.search(q) or len(models) > 1:
        for values in (models, revisions, dates, years):
            distinct = list(dict.fromkeys(values))
            if 2 <= len(distinct) <= 3:
                return distinct
    return []


def probes(query):
    q = fold(query[:1024])
    fr = translate(q)
    plans = [fr] if fr else []
    if re.search(r"\b(?:french|francais)\b", q) and re.search(r"\b(?:bids?|notices?|tender)\b", q):
        plans.append("avis francais ouverture plis " + " ".join(re.findall(r"\b[A-Z]{2,}\b", query)))
    plans.extend(_QUOTE.findall(q)[:1])
    sides = _sides(q)
    if sides:
        base = q
        for side in sides:
            base = base.replace(side, " ")
        plans.extend(side + " " + base for side in sides)
    elif _PAIR.search(q):
        parts = re.split(r"\s+(?:and|et|vs\.?|versus|و)\s+|\s+و(?=ال)", q, maxsplit=1)
        if len(parts) == 2:
            prefix = re.split(r"\s+(?:of|for|between|entre|de|pour|بين)\s+", parts[0], maxsplit=1)
            if len(prefix) == 2:
                parts[1] = prefix[0] + " " + parts[1]
            plans.extend(translate(p) or p for p in parts)
    if _MODEL.search(q) or _PAIR.search(q) or _YEAR.search(q):
        focus = " ".join(t for t in tokens(q) if not is_stop(t) and len(t) > 2
                         and not any(c.isdigit() for c in t))
        if len(focus.split()) >= 2:
            plans.append(focus)
    return list(dict.fromkeys(p for p in plans if p.strip()))[:4]


def supplement(query, collection, limit, check_budget):
    best = {}
    for probe in probes(query):
        check_budget()
        expr = fts_query(probe)
        if expr:
            for i, (cid, _) in enumerate(collection.search_bm25(expr, min(limit, 12))):
                best[cid] = max(best.get(cid, 0), 1 / (1 + i * .25))
    return sorted(best, key=lambda c: -best[c])[:min(limit, 16)]


def table_cell(q, body):
    """Only link a year to a value when both axes align without guessing."""
    header = None
    found = []
    normalized = re.sub(r"\s*([-–/])\s*", "-", q)
    for line in body.splitlines()[:48]:
        if "|" not in line:
            continue
        cells = [s.strip() for s in line.split("|")]
        names = [re.sub(r"\s*([-–/])\s*", "-", fold(c)) for c in cells]
        periods = [i for i, c in enumerate(names) if _PERIOD.fullmatch(c) or _YEAR.fullmatch(c)]
        if len(periods) >= 2 and not re.search(r"\d", names[0]):
            matches = [i for i in periods if re.search(r"(?<![\d-])" + names[i] + r"(?![\d-])", normalized)]
            header = (len(cells), matches[0], cells[matches[0]]) if len(matches) == 1 else None
        elif header and len(cells) == header[0] and cells[header[1]]:
            label = re.sub(r"(?<=[^\W\d_])\d{1,2}$", "", names[0])
            if len(label) >= 3 and re.search(r"(?<!\w)" + re.escape(label) + r"(?!\w)", q):
                found.append(dict(row=cells[0], column=header[2], value=cells[header[1]]))
    return found[0] if len(found) == 1 else None


def refine(query, ids, rows, scores, evidence, check_budget):
    """Prefer local phrases, aligned rows and independent sources for comparisons."""
    q = fold(query[:1024])
    fr = fold(translate(q))
    phrases = _QUOTE.findall(q)
    periods = {re.sub(r"\s+", "", p) for p in _PERIOD.findall(q)}
    terms = {w for w in tokens(q)[:48] if len(w) > 2 and not is_stop(w)}
    translated = set(tokens(fr))
    french_notice = {"avis", "francais"} <= translated or (
        "french" in terms and ("notice" in q or "tender" in q))
    numeric = re.search(r"\b(?:limits?|ceiling|threshold|income|boundary|montant|combien|prix|taux)\b", q)
    units = re.search(r"\b(?:frequenc(?:y|ies)|voltage|current|power|temperature|pressure|efficiency)\b", q)
    dates = re.search(r"\b(?:date[s]?|when|quand|ouverture)\b", q)
    best = {}
    sides = _sides(q)
    compare = _PAIR.search(q) or sides
    for cid in ids:
        check_budget()
        row = rows[cid]
        body = fold(row.text[:2200])
        name = fold(row.doc_name[:240]).replace("_", " ")
        factor = 1.
        if any(p in body for p in phrases):
            factor += 1.6
        if "|" in body:
            if _YEAR.search(q):
                cell = table_cell(q, row.text[:2200])
                if cell:
                    evidence.setdefault(cid, {})["table_cell"] = cell
                    factor += 2.
            lines = body.splitlines()[:48]
            labels = [re.sub(r"\d+$", "", line.split("|", 1)[0].strip()).strip()
                      for line in lines if "|" in line and re.search(r"\d", line)]
            if any(len(label) >= 6 and label in q for label in labels):
                factor += 3.
            overlap = max((len(terms.intersection(tokens(line.split("|", 1)[0])))
                           for line in lines if "|" in line and re.search(r"\d", line)), default=0)
            if overlap >= 2:
                factor += min(1.5, overlap * .45)
            if periods and any(p in re.sub(r"\s+", "", body) for p in periods):
                factor += .8
        if translated:
            matched = translated.intersection(tokens(name + " " + body))
            factor += min(2., .35 * len(matched))
            if len(matched) >= 2 and re.search(r"\d+\s*(?:jours|mois|ans)\b", body):
                factor += 1.
        if french_notice and "avis" in name and re.search(r"\b(?:fr|francais)\b", name):
            factor += 4.
        if numeric and re.search(r"[$€£]\s*\d|(?:\d[,.]\d{2,3}){1,3}\b", body):
            factor += 1.5
        if units and re.search(r"\d[\s-]*(?:[kmg]?hz|[mμ]?a|[mk]?v|[mk]?w|°c|%)(?!\w)", body):
            factor += 1.
            if units[0].startswith("frequenc") and re.search(r"\d[\s-]*[kmg]?hz\b", body):
                factor += 2.
        if compare and numeric and len(re.findall(r"[$€£]\s*\d", body)) >= 2:
            factor += 2.
        if dates and re.search(r"\b\d{1,2}[\s/-](?:[a-z]+|\d{1,2})[\s/-]20\d{2}\b", body):
            factor += 1.
        if terms and re.search(r"\d", body):
            # Reward tight spans of content words near a measurable value.
            local = max((len(terms.intersection(tokens(line))) for line in body.splitlines()[:50]
                         if re.search(r"\d", line)), default=0)
            if local >= 2:
                factor += min(1., local / len(terms))
        if factor > 1:
            scores[cid] *= factor
            evidence.setdefault(cid, {})["focus_multiplier"] = round(factor, 3)
        if compare and (row.doc_key not in best or scores[cid] > scores[best[row.doc_key]]):
            best[row.doc_key] = cid
    if len(best) >= 2:
        leaders = sorted(best.values(), key=lambda c: -scores[c])
        selected = []
        for side in sides:
            match = next((c for c in leaders if c not in selected and side in fold(rows[c].doc_name)), None)
            if match is not None:
                selected.append(match)
        peak = scores[leaders[0]]
        for cid in selected if len(selected) >= 2 else leaders[:2]:
            if scores[cid] >= .15 * peak:
                scores[cid] = max(scores[cid], .99 * peak)
                evidence.setdefault(cid, {})["comparison_source"] = True
