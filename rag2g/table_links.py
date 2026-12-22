"""Bounded joins over already retrieved tables. No inferred organization aliases."""
import re

from .verification import _codes, _field, _labels, _names, _normalize, _values, abstain


_ROLES = (
    ("project director", "project manager", "directeur de projet", "directrice de projet",
     "chef de projet", "مدير المشروع", "مديره المشروع"),
    ("site manager", "conducteur de travaux", "conductrice de travaux", "مسير الاشغال"),
)
_KEYS = {
    "lot": ("lot", "lot number", "حصه", "الحصه"),
    "project": ("project", "projet", "مشروع", "المشروع"),
    "department": ("department", "departement", "قسم", "القسم"),
}
_ORG = ("organization", "organisation", "company", "organisme", "supplier", "winner",
        "contractor", "attributaire", "titulaire", "الشركه", "المقاول", "الهييه")


def _cells(line):
    return [s.strip() for s in _normalize(line).strip("|").split("|")]


def _records(tables, columns):
    for row, lines in tables:
        for i, (header, names) in enumerate(lines):
            positions = [[j for j, name in enumerate(names) if name in group] for group in columns]
            if any(len(p) != 1 for p in positions):
                continue
            for line, cells in lines[i+1:]:
                if len(cells) == len(names):
                    yield row, header, line, [cells[p[0]] for p in positions]
            break


def _citation(row, header, line):
    return dict(doc_key=row.doc_key, doc_name=row.doc_name, chunk_id=row.id,
                text=header + "\n" + line)


def table_contact(query, ids, rows, check_budget):
    """Resolve one numbered assignment, optionally via an approved subcontract."""
    if len(query) > 1024 or not ids:
        return
    q = _normalize(query)
    field = _field(query, q)
    if field not in ("email", "telephone") or _codes(q) or _names(query) - {"lot"}:
        return
    refs = [(key, num) for word, num in _labels(q) for key, names in _KEYS.items()
            if word in names and len(num) < 4]
    if len(refs) != 1 or len(re.findall(r"\d+", q)) != 1:
        return
    key, number = refs[0]
    roles = [group for group in _ROLES if any(name in q for name in group)]
    subcontract = re.search(r"\b(?:subcontractor|sous-traitant|المناول)\b", q)
    if len(roles) + bool(subcontract) != 1 or re.search(
            r"\b(?:former|previous|assistant|deputy|ancien|adjoint|السابق|نائب)\b", q):
        return
    tables = []
    for row in rows.values():
        check_budget()
        if row.kind == "table" and len(row.text) <= 4096:
            tables.append((row, [(s, _cells(s)) for s in row.text.splitlines() if "|" in s]))
    matches = {}
    for row, header, line, (ref, org) in _records(tables, (_KEYS[key], _ORG)):
        if ref == number:
            matches.setdefault(org, _citation(row, header, line))
    if not matches:
        return
    if len(matches) != 1 or len(next(iter(matches)).split()) < 2:
        return [], abstain("conflicting_assignments", len(ids))
    company, source = next(iter(matches.items()))
    source["via"] = company
    extra = []
    if subcontract:
        columns = (("main contractor", "entreprise principale", "المقاول الرييسي"),
                   ("subcontractor", "sous-traitant", "المناول المقترح"),
                   ("scope", "objet", "موضوع المناوله"), ("decision", "avis", "الراي"))
        suppliers = {}
        for row, header, line, (parent, supplier, scope, decision) in _records(tables, columns):
            if parent != company or decision not in ("approved", "accepte", "favorable", "قبول"):
                continue
            topic = scope.split()[-2:]
            if len(supplier.split()) >= 2 and len(topic) == 2 and re.search(
                    r"\b[بل]?" + re.escape(" ".join(topic)) + r"\b", q):
                suppliers.setdefault(supplier, _citation(row, header, line))
        if len(suppliers) != 1:
            return [], abstain("ambiguous_subcontract", len(ids))
        company, link = next(iter(suppliers.items()))
        link["via"] = company
        extra.append(link)
    found = {}
    for row, lines in tables:
        check_budget()
        if row.doc_key == source["doc_key"]:
            continue
        for line, cells in lines:
            if company not in cells or (roles and not set(roles[0]).intersection(cells)):
                continue
            values = _values(field, line)
            if values:
                if field == "email" and len(set(values)) > 1:
                    return [], abstain("ambiguous_contact", len(ids))
                found.setdefault(tuple(values), []).append((row.id, line))
    if len(found) != 1:
        return [], abstain("ambiguous_contact" if found else "missing_contact", len(ids))
    eligible = dict(next(iter(found.values())))
    cid = next((i for i in ids if i in eligible), None)
    if cid is None:
        return [], abstain("missing_contact", len(ids))
    source.update(contact_line=eligible[cid], additional=extra)
    return [cid], dict(decision="supported", confidence="low", reason="linked_table_rows",
                       checked=len(ids), field=field, sources={cid: source})
