"""LLM-free multi-hop ("bridge") retrieval.

  "Quel est le téléphone de la gérante de SNTR ?"
   hop 1  In the top hybrid chunks, score every LINE against the question's words (a table
          row is scored together with its header). Entities sitting on the best lines become
          bridges:  "Salma Benjelloun - Gérante" matches "gérante"  ->  bridge = Salma Benjelloun.
   hop 2  Chunks that mention a bridge entity, ranked by
            bridge weight x (1 + lexical overlap with the question)
                          x (1 + bonus if the chunk holds an entity of the ASKED type)
          "téléphone" asks for a phone number, "qui" for a name, "montant" for an amount...

No relation extraction: the line is the relation. Cost: a few hundred short strings per query.
"""
from __future__ import annotations

import math
import re
from functools import lru_cache

from .extract import extract_regex
from .text import fold, is_stop, stem, stem_lang, tokens

# question cue -> entity types that can answer it (checked in order; first match wins).
# French, English and Arabic cues (Arabic with or without the article / hamza).
_ANSWER_TYPES: list[tuple[re.Pattern, set[str]]] = [
    (re.compile(r"t[ée]l[ée]phone|\bt[ée]l\b|portable|joindre|appeler|rappeler|\bphone\b|\bmobile\b|"
                r"\bcall\b|\breach\b|هاتف|جوال|الاتصال|يتصل|محمول", re.I), {"telephone"}),
    (re.compile(r"e-?mail|courriel|\bmail\b|بريد|إيميل|ايميل", re.I), {"email"}),
    (re.compile(r"\biban\b|\brib\b|coordonn[ée]es bancaires|\bbic\b|swift|bank details|account number|"
                r"الحساب البنكي|رقم الحساب|حساب بنكي|آيبان|ايبان", re.I), {"iban"}),
    (re.compile(r"montant|\bprix\b|co[uû]t|combien co[uû]t|\bsomme\b|\bvaleur\b|budget|\btotal\b|tarif|"
                r"\bpay[ée]|factur|\bamount\b|\bprice\b|\bcosts?\b|\bsum\b|\bvalue\b|\bfees?\b|\bpaid\b|"
                r"\binvoic|\bworth\b|مبلغ|قيمة|ثمن|سعر|تكلفة|كلفة|ميزانية|إجمالي|اجمالي|مجموع|بكم", re.I), {"montant"}),
    (re.compile(r"\bquand\b|quelle date|\bdate\b|à quel moment|depuis quand|\bjour\b|\bwhen\b|what day|"
                r"\bdeadline\b|متى|تاريخ|موعد|يوم", re.I), {"date"}),
    (re.compile(r"\bnom\b|signataire|g[ée]rant|pr[ée]sident|responsable|gestionnaire|directeur|"
                r"chef de projet|contact|interlocuteur|repr[ée]sentant|\bname\b|signator|\bsigned\b|"
                r"\bmanager\b|\bdirector\b|\bhead of\b|\bchair|\bceo\b|representative|"
                r"اسم|مسؤول|مدير|رئيس|ممثل|وقع|الموقع|المكلف|مسير", re.I), {"nom", "per"}),
    (re.compile(r"num[ée]ro|r[ée]f[ée]rence|\bn°|identifiant|\bcode\b|matricule|\bice\b|\bnumber\b|"
                r"\bref\b|\bid\b|registration|رقم|مرجع|رمز", re.I), {"reference"}),
]
_AMOUNT_CUE = _ANSWER_TYPES[3][0]
_WHO = re.compile(r"^\s*(?:(?:(?:par|à|a|de|avec|pour)\s+)?qui\b|(?:(?:by|to|from|with|for)\s+)?(?:who|whom)\b|"
                  r"(?:من|مَن)\s+(?!أي|اي))", re.I)
_INTERROG = re.compile(r"\b(?:quel(?:le)?s?|lequel|laquelle|lesquel(?:le)?s|combien|quand|what|which|how much|"
                       r"how many|when|ما|ماذا|كم|بكم|متى|أي|أية|اي)\b", re.I)
_WHEN = {"quand", "when", "متي"}
_HOW_MUCH = {"combien", "how much", "how many", "كم", "بكم"}
_FOCUS_WORDS = 2         # content words after the interrogative that name what is asked
_WORD = re.compile(r"\w+")

# (amounts are not bridges: the same figure recurs by coincidence across price tables)
BRIDGE_TYPES = {"nom", "sigle", "reference", "norme", "per", "org", "loc", "misc"}
NAME_TYPES = {"nom", "per", "org"}       # names are in most chunks: weak evidence on their own
PREFIX = 6                               # French word match on 6-char stem prefixes
                                         # ("présidait"/"président" -> "presid")
NEXT_LINE_DECAY = 0.8                    # weight of an entity found on the line after the match
MIN_COVER = 0.5                          # hop-2 chunk must answer >= half of the rest of the question
PREFIX_W = 0.85                          # a shared prefix counts less than the same stem
BYLINE = 12                              # a short line naming a person speaks for its document
PROX_MIN = 16                            # lines longer than this (tokens) weigh words by distance
PROX_SCALE = 6.0                         #   ... half weight lost at PROX_SCALE tokens
LINE_MISS = 0.5                          # hop 2: asked type in the table but not on the bridge's row
NEAR_LINES = 3                           #   ... prose: lines around the bridge's line
CONFIRM_W = 0.5                          #   ... weight of the bridge line repeating hop 1's words


def answer_types(question: str) -> set[str]:
    """Entity types that can answer `question` (empty = unknown).

    The cue is looked for in the few words that follow the interrogative ("Quel est le
    NUMÉRO DE TÉLÉPHONE de la gérante..." -> telephone; "Quelles ANOMALIES sont assignées
    à la gérante..." -> unknown, not a name). Without an interrogative (imperative
    phrasing) the whole question is scanned."""
    if _WHO.search(question):
        return {"nom", "per", "org"}
    m = _INTERROG.search(question)
    if m and fold(m.group(0)) in _WHEN:
        return {"date"}
    if m and fold(m.group(0)) in _HOW_MUCH:   # a quantity: an amount if money is mentioned at all
        return {"montant"} if _AMOUNT_CUE.search(question) else set()   # ("À combien ... le COÛT ?")
    window = question
    if m:
        rest, n, end = question[m.end():], 0, 0
        for w in _WORD.finditer(rest):
            if len(w.group(0)) > 2 and not is_stop(w.group(0)):
                n, end = n + 1, w.end()
                if n == _FOCUS_WORDS:
                    break
        window = rest[:end]
    for pat, types in _ANSWER_TYPES:
        if pat.search(window):
            return types
    return set()


@lru_cache(maxsize=16384)
def _content_stem(token: str) -> str | None:
    f = fold(token)
    if is_stop(token) or len(f) < 3 or f.isdigit():
        return None
    return stem(token)


def content_stems(text: str, exclude: set[str] | None = None) -> set[str]:
    out = {s for s in map(_content_stem, tokens(text)) if s}
    return out - exclude if exclude else out


def _number(token: str) -> str | None:
    """A short number names a lot, an article, a year ("lot 6", "novembre 2025"): kept for
    line matching, where "lot 3" and "lot 6" must differ."""
    f = fold(token)
    return f if f.isdigit() and len(f) <= 4 else None


def _term_key(token: str) -> str | None:
    return _content_stem(token) or _number(token)


def number_terms(text: str) -> set[str]:
    return {n for n in map(_number, tokens(text)) if n}


@lru_cache(maxsize=16384)
def _forms(token: str) -> tuple[frozenset, frozenset] | None:
    """(full stems, PREFIX-char prefixes) of a word under French AND English rules:
    "chaired" (English) must meet "chairs", which French rules leave as "chaired"."""
    n = _number(token)
    if n:
        return frozenset({n}), frozenset({n})
    if _content_stem(token) is None:
        return None
    full = frozenset({stem(token), stem_lang(token, "en")})
    return full, frozenset(s[:PREFIX] for s in full)


def _q_terms(question: str, exclude: set[str]) -> dict[str, tuple[frozenset, frozenset]]:
    """{canonical stem (the idf / 'used' key): (full forms, prefixes)} of the question."""
    out: dict[str, tuple[frozenset, frozenset]] = {}
    for t in tokens(question):
        f = _forms(t)
        s = _term_key(t)
        if f and s not in exclude:
            full, pre = out.get(s, (frozenset(), frozenset()))
            out[s] = (full | f[0], pre | f[1])
    return out


def _match(q_terms: dict, toks: list[str], prefixes=None) -> dict[str, tuple[float, list[tuple[int, float]]]]:
    """{question stem: (best factor, [(token position, factor)])} on `toks`; factor 1.0 for the
    same stem, PREFIX_W for a shared prefix only."""
    hits: dict[str, tuple[float, list[tuple[int, float]]]] = {}
    for pos, t in enumerate(toks):
        f = _forms(t)
        if not f or (prefixes is not None and prefixes.isdisjoint(f[1])):
            continue
        for s, (full, pre) in q_terms.items():
            if not f[1].isdisjoint(pre):
                fac = PREFIX_W if f[0].isdisjoint(full) else 1.0
                best, where = hits.get(s, (0.0, []))
                where.append((pos, fac))
                hits[s] = (max(best, fac), where)
    return hits


def _prefixes(text: str) -> set[str]:
    out: set[str] = set()
    for t in tokens(text):
        f = _forms(t)
        if f:
            out |= f[1]
    return out


def _covered(q_stems: set[str], prefixes: set[str]) -> set[str]:
    return {s for s in q_stems if s[:PREFIX] in prefixes or stem_lang(s, "en")[:PREFIX] in prefixes}


def _lines(text: str, kind: str) -> list[str]:
    """Non-empty lines; a table row is read with its header, cell by cell when the cells line
    up ("Fonction Directrice générale | Courriel s.garnier@...") so that word distance on the
    line means something."""
    lines = [ln for ln in text.split("\n") if ln.strip()]
    if kind == "table" and len(lines) > 1:
        header = lines[0]
        hc = header.split("|")
        out = []
        for ln in lines[1:]:
            rc = ln.split("|")
            out.append(" | ".join(f"{h.strip()}: {c.strip()}" for h, c in zip(hc, rc))
                       if len(rc) == len(hc) > 1 else header + " " + ln)
        return out
    return lines


# job titles that follow a name in signature blocks and directory cells
# ("Dr Layla Tazi Director General", "James Whitfield Regional Sales Director")
_ROLE = {"director", "directeur", "directrice", "general", "generale", "manager", "officer", "head", "chief",
         "chef", "president", "presidente", "responsable", "charge", "chargee", "engineer", "ingenieur",
         "sales", "commercial", "commerciale", "coordinator", "coordinateur", "coordinatrice", "specialist",
         "leader", "secretary", "secretaire", "treasurer", "tresorier", "ceo", "cfo", "cio", "cto", "deputy",
         "adjoint", "adjointe", "vice", "senior", "project", "projet", "technical", "technique", "medical",
         "medicale", "financial", "financier", "financiere", "administrative", "administratif", "regional",
         "regionale", "procurement", "programme", "program", "operations", "managing", "partner", "associe",
         "gerant", "gerante", "pharmacien", "pharmacienne", "conseiller", "conseillere", "advisor", "adviser",
         "consultant", "consultante", "inspector", "inspecteur", "inspectrice", "superviseur", "supervisor"}


@lru_cache(maxsize=1024)
def _ents(line: str) -> tuple:
    out = []
    for e in extract_regex(line):
        if e.type not in BRIDGE_TYPES:
            continue
        words = tokens(e.label)
        cut = next((i for i, w in enumerate(words) if i >= 2 and fold(w) in _ROLE), None)
        if cut is not None and e.key.startswith(("name:", "xlit:", "concept:")):
            out += [x for x in extract_regex(" ".join(words[:cut])) if x.type in BRIDGE_TYPES]
        else:
            out.append(e)
    seen: set[str] = set()
    return tuple(e for e in out if not (e.key in seen or seen.add(e.key)))


def is_person(label: str) -> bool:
    """A person's name rather than an organisation's: organisation names end on a word of the
    organisation lexicon ("... Construction", "... Digital", "... Committee"), person names on
    a surname, and most of their words are not dictionary words."""
    from .concepts import _concept
    toks = tokens(label)
    words = [w for w in toks if len(w) > 1 and not is_stop(w)]
    initials = len(toks) - len([w for w in toks if len(w) > 1])        # "S. Larbi"
    if not words or not 2 <= len(words) + initials <= 6 or any(w.isdigit() for w in words):
        return False
    known = [bool(_concept(w)) for w in words]
    return not known[-1] and known.count(False) >= known.count(True)


def _position(label: str, folded: list[str]) -> int | None:
    first = [fold(w) for w in tokens(label) if len(w) > 1]
    for w in first[:2]:
        if w in folded:
            return folded.index(w)
    return None


def _wrapped(lines: list[str], i: int, kind: str) -> str:
    """The line, plus the next one when a sentence (and maybe a name) runs over the break:
    "... officer, Ms. Leila" / "Chaouch, and includes ..." (PDF text keeps the layout's breaks)."""
    line = lines[i]
    if kind == "table" or i + 1 >= len(lines) or line.rstrip()[-1:] in ".!?:;|" or len(line) < 40:
        return line
    return line + " " + lines[i + 1]


# "who signed": signature blocks name the signatories without the word "signed"
_SIGN_WORD = re.compile(r"^(?:sign|وق[ّ]?ع|يوقع|الموقع|توقيع|امض|أمض|إمض)", re.I)
_CLOSING = re.compile(r"\bfait [àa]\b|\bdone (?:at|in)\b|\bsigned (?:in|at|on)\b|\bsign[ée] [àa]\b|حرر\s*ب|"
                      r"\(signature|signature et cachet|lu et approuv", re.I)
_PARTY = re.compile(r"^\W*(?:for|pour|signed for|sign[ée] pour|on behalf of|au nom de|عن|وعن)\b", re.I)


def signature_lines(row, last_of_doc: bool) -> set[int]:
    """Indexes (in _lines order) of the lines of a chunk that sit in a signature block: after a
    closing formula ("Fait à ..., le ...", "Signed in ...", "حرر ب..."), or anywhere in the
    last chunk of a document when that chunk is short (the formula ended the chunk before)."""
    lines = _lines(row.text, row.kind)
    out: set[int] = set()
    start = None
    for i, ln in enumerate(lines):
        if _CLOSING.search(ln):
            start = i
    if start is not None:
        out.update(range(start, len(lines)))
    elif last_of_doc and len(lines) <= 15:
        out.update(range(len(lines)))
    for i, ln in enumerate(lines):          # "For the Supplier: ..." / "Pour le titulaire : ..."
        if _PARTY.match(ln):
            out.add(i)
    return out


def find_bridges(question: str, q_entity_keys: set[str], top_chunks: list[tuple[object, float]],
                 idf: dict[str, float], max_bridges: int = 6,
                 signature: dict[int, set[int]] | None = None, sources=None) -> dict[str, tuple[float, frozenset]]:
    """hop 1: {entity_key: (weight, question stems the bridge line used up)} from the lines of
    the top chunks that match the question.

    top_chunks: [(ChunkRow, chunk_weight in 0..1)].
    signature: {chunk id: line indexes in a signature block}; when the question asks who signed,
      a person on those lines matches the signing words ("signé", "signed", "وقع").

    On a long line every matched word counts more the closer it sits to the entity
    ("..., représenté par son Directeur général M. X, et la société Y, représentée par sa
    Directrice générale Mme Z": "directrice générale" -> Z, not X), and an exact stem counts
    more than a shared prefix ("directrice" vs "directeur")."""
    # the question's own entities must not drive line matching ("SNTR" is in every SNTR line)
    q_entity_words = {stem(t) for k in q_entity_keys for t in tokens(k.split(":", 1)[-1])}
    q_terms = _q_terms(question, q_entity_words)
    if not q_terms:
        return {}
    q_mass = sum(idf.get(s, 1.0) for s in q_terms)
    sign = {s for s in q_terms if any(_SIGN_WORD.match(t) and _content_stem(t) == s for t in tokens(question))}
    if any(k.startswith("name:") and is_person(k[5:]) for k in q_entity_keys):
        sign = set()                        # "the company whose contract John Carter signed": not "who signed"
    bridges: dict[str, tuple[float, frozenset]] = {}
    # a signature closes its whole document, a byline heads it: the person inherits the words
    # of the line that best matches the question in that document ("signé l'AVIS D'ATTRIBUTION
    # DÉFINITIVE", "préparé la PRÉSENTATION DU COMITÉ DE PILOTAGE DE NOVEMBRE 2025")
    doc_best: dict[str, dict[str, tuple[float, list[int]]]] = {}
    prefixes = frozenset().union(*(pre for _, pre in q_terms.values()))

    def byline_terms(doc_key):
        # Only a person's signature or byline needs the document-wide pass.
        if doc_key not in doc_best:
            best, mass = {}, 0.0
            for source, _ in top_chunks:
                if source.doc_key != doc_key:
                    continue
                for line in _lines(source.text, source.kind):
                    matches = _match(q_terms, tokens(line), prefixes)
                    hits = {s: (f, []) for s, (f, _) in matches.items() if s not in sign}
                    m = sum(idf.get(s, 1.0) * f for s, (f, _) in hits.items())
                    if m > mass:
                        best, mass = hits, m
            doc_best[doc_key] = best
        return doc_best[doc_key]

    def add(e, score, hit):
        if score > bridges.get(e.key, (0.0,))[0]:
            bridges[e.key] = (score, frozenset(hit))
            if sources is not None:
                sources[e.key] = (row, e.label)

    for row, cw in top_chunks:
        lines = _lines(row.text, row.kind)
        sig = (signature or {}).get(row.id, set()) if sign else set()
        for i, line in enumerate(lines):
            text = _wrapped(lines, i, row.kind)
            toks = tokens(text)
            hits = _match(q_terms, toks, prefixes)
            in_sig = i in sig
            if not hits and not in_sig:
                continue
            ents = [e for e in _ents(text) if e.key not in q_entity_keys]
            if text is not line:            # the next line's own entities belong to the next line
                nxt = {e.key for e in _ents(lines[i + 1])}
                ents = [e for e in ents if e.key not in nxt]
            decay = 1.0
            if not ents and i + 1 < len(lines) and hits:
                # label on one line, value on the next (signature blocks, OCR'd forms):
                # "Le Président de la commission" / "M. Hicham EL OUAZZANI"
                decay = NEXT_LINE_DECAY
                ents = [e for e in _ents(lines[i + 1]) if e.key not in q_entity_keys]
                toks = []
            if not ents:
                continue
            far = len(toks) > PROX_MIN or (row.kind == "table" and " | " in text)   # cells side by side
            folded = [fold(t) for t in toks] if far else []
            for e in ents:
                eh = dict(hits)
                if (in_sig or (hits and len(toks) <= BYLINE)) and is_person(e.label):
                    # a signature or a byline ("Prepared by: S. Larbi", "Chair: L. Bensaada")
                    # is about its whole document: the person inherits the words that describe it
                    for s, v in byline_terms(row.doc_key).items():
                        eh.setdefault(s, v)
                    if in_sig:
                        for s in sign:
                            eh[s] = (1.0, [])
                if not eh:
                    continue
                pos = _position(e.label, folded) if far else None
                mass = 0.0
                for s, (fac, where) in eh.items():
                    if pos is not None and where:     # the nearest occurrence, exact stems first
                        fac = max(f * (0.5 + 0.5 / (1.0 + abs(p - pos) / PROX_SCALE)) for p, f in where)
                    mass += idf.get(s, 1.0) * fac
                add(e, mass / q_mass * cw * decay, eh)
    best = sorted(bridges.items(), key=lambda kv: -kv[1][0])[:max_bridges]
    return {k: v for k, v in best if v[0] > 0}


def _bridge_lines(lines: list[str], labels) -> list[int]:
    """Lines that name one of the bridge's labels, in any word order ("GARNIER Sophie" for
    "Sophie Garnier")."""
    out = []
    want = [w for w in ({fold(t) for t in tokens(lb) if len(t) > 1} for lb in labels) if w]
    for i, ln in enumerate(lines):
        words = {fold(t) for t in tokens(ln)}
        if any(w <= words for w in want):
            out.append(i)
    return out


def rank_hop2(question: str, candidates: dict[int, tuple], rows: dict[int, object],
              chunk_types: dict[int, set[str]], idf: dict[str, float], want: set[str],
              q_entity_keys: set[str], dense: dict[int, float] | None = None) -> list[tuple[int, float, bool]]:
    """hop 2: candidates = {chunk_id: (bridge weight, stems used by hop 1[, bridge labels])};
    dense = {chunk_id: similarity in 0..1, 1 = as close to the question as the best chunk of
    the collection, 0 = not in its dense top-C} (optional).

    A hop-2 chunk is scored on the part of the question hop 1 did NOT use: for "téléphone de
    la gérante de SNTR", "gérante" found the bridge, the target must answer "téléphone".
        cover = mean(lexical cover of the rest of the question, dense similarity)
        score = bridge weight x (1 + cover) x (1 + type bonus) x (1 + CONFIRM_W x confirm)
    The type bonus is 1 - (share of candidates holding the asked type): no bonus when every
    candidate has one (names). When the bridge's own line (a directory row with its header, or
    a sentence and the next line) is found, the asked type must sit there for the full bonus
    (a directory of 28 people holds 28 e-mails: only the bridge's row answers), and `confirm`
    is the share of the words hop 1 used that this line repeats ("GARNIER Sophie | ... |
    Directrice générale | s.garnier@..." confirms "la directrice générale").
    Returns [(chunk_id, score, confident)] best first, where confident = holds a selective
    asked type (phone, amount, date, ID...) or its cover reaches MIN_COVER."""
    q_entity_words = {stem(t) for k in q_entity_keys for t in tokens(k.split(":", 1)[-1])}
    q_stems = content_stems(question, exclude=q_entity_words)
    ids = [c for c in candidates if c in rows]
    if not ids:
        return []
    typed = {c: bool(want and (chunk_types.get(c, set()) & want)) for c in ids}
    bonus = 1.0 - sum(typed.values()) / len(ids)
    selective = bool(want - NAME_TYPES)
    through = next(iter(want)) if len(want) == 1 else None
    question_terms = _q_terms(question, q_entity_words) if any(typed.values()) else {}
    out = []
    for cid in ids:
        bw, used = candidates[cid][:2]
        labels = candidates[cid][2] if len(candidates[cid]) > 2 else ()
        r = rows[cid]
        rest = q_stems - used
        mass = sum(idf.get(s, 1.0) for s in rest) or 1.0
        lex = sum(idf.get(s, 1.0) for s in _covered(rest, _prefixes(r.context + "\n" + r.text))) / mass
        cover = (lex + dense.get(cid, 0.0)) / 2 if dense else lex
        level, confirm = (1.0 if typed[cid] else 0.0), 0.0
        if labels and typed[cid]:
            lines = _lines(r.text, r.kind)
            at = _bridge_lines(lines, labels)
            if at:
                # a table row stands alone; in prose a contact block sits around the name
                lo, hi = (0, 1) if r.kind == "table" else (-NEAR_LINES, NEAR_LINES + 1)
                near = " ".join(lines[j] for j in sorted({j for i in at for j in range(max(0, i + lo),
                                                                                         min(i + hi, len(lines)))}))
                if r.kind == "table" and not {e.type for e in extract_regex(near, through=through)} & want:
                    level = LINE_MISS          # the asked value is in the table, not on the bridge's row
                u = sum(idf.get(s, 1.0) for s in used) or 1.0
                terms = {s: v for s, v in question_terms.items() if s in used}
                confirm = sum(idf.get(s, 1.0) * f for s, (f, _) in _match(terms, tokens(near)).items()) / u
        score = bw * (1.0 + cover) * (1.0 + bonus * level) * (1.0 + CONFIRM_W * confirm)
        confident = (typed[cid] and selective and level == 1.0) or lex >= MIN_COVER or cover >= MIN_COVER
        out.append((cid, score, confident))
    out.sort(key=lambda kv: -kv[1])
    return out


def idf_table(col, stems: set[str]) -> dict[str, float]:
    """BM25-style idf of each stem from the FTS5 vocabulary (1 SQL query)."""
    if not stems:
        return {}
    n = max(col.chunk_count(), 1)
    df = col.term_doc_freq(stems)
    return {s: math.log(1 + (n - df.get(s, 0) + 0.5) / (df.get(s, 0) + 0.5)) for s in stems}
