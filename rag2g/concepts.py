"""Language-independent keys for organisation names.

Company names are usually translated, not transliterated: "Blue Valley Water" / "Eaux de la
Vallée Bleue" / "مياه الوادي الأزرق". Each word is mapped to a concept through a trilingual
lexicon of the words organisation names are made of (data/org_lexicon.tsv); a word the lexicon
does not know (a proper noun: "Nimbus", "نيمبوس") is kept as its consonant skeleton, which
Latin and Arabic spellings share. Word order, connectors, legal forms and generic "company"
words are ignored. The sorted set is the key:

    concept:blue valley water      (same for the three names above)

A key is only made when every word is resolved and at least one comes from the lexicon (a name
made only of proper nouns is a person or a brand: the transliteration key covers those).
"""
from __future__ import annotations

import gzip
import hashlib
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .text import _ar_stem, fold, is_arabic, is_stop, stem_lang

LEXICON = Path(__file__).resolve().parent / "data" / "org_lexicon.tsv"
COMPILED = LEXICON.with_suffix(".tsv.gz")
_AR_PREFIXES = ("وبال", "وال", "فال", "بال", "كال", "لل", "ال", "و", "ب", "ل")
# generic organisation-type words: "Société X" and "X Ltd" name the same company
_GENERIC = {"company", "societe", "compagnie", "entreprise", "firm", "corporation", "corp", "co",
            "شركه", "مؤسسه", "مقاوله", "etablissement", "establishment", "group", "groupe", "مجموعه",
            "holding", "ets", "ste"}


def _ar_variants(w: str) -> list[str]:
    g = fold(w)
    out = [g]
    for p in _AR_PREFIXES:
        if g.startswith(p) and len(g) - len(p) >= 2:
            out.append(g[len(p):])
    out += [_ar_stem(v) for v in list(out)]
    return list(dict.fromkeys(v for v in out if v))


def _compile_lexicon() -> tuple[dict[str, str], dict[str, str]]:
    """(surface form -> concept, stem -> concept); concepts starting with '_' are ignorable."""
    surf: dict[str, str] = {}
    stems: dict[str, str] = {}
    for line in LEXICON.read_text(encoding="utf-8").splitlines():
        cols = line.split("\t")
        if len(cols) < 4 or not cols[0].strip():
            continue
        cid = cols[0].strip()
        forms = [f.strip() for col in cols[1:4] for f in col.split(",") if f.strip()]
        for f in forms:
            for part in [f] if " " not in f else []:          # multi-word forms are skipped
                if is_arabic(part):
                    for v in _ar_variants(part):
                        surf.setdefault(v, cid)
                else:
                    surf.setdefault(fold(part), cid)
                    for lang in ("fr", "en"):
                        stems.setdefault(stem_lang(part, lang), cid)
    return surf, stems


def _lexicon_tag():
    from .text import TEXT_FORMAT
    return " ".join(("v1", TEXT_FORMAT, version("snowballstemmer"),
                     hashlib.sha256(LEXICON.read_bytes().replace(b"\r\n", b"\n")).hexdigest()))


@lru_cache(maxsize=1)
def _lexicon() -> tuple[dict[str, str], dict[str, str]]:
    """Load static language data without filling the runtime word caches."""
    try:
        with gzip.open(COMPILED, "rt", encoding="utf8") as stream:
            if stream.readline().rstrip() == _lexicon_tag():
                tables = ({}, {})
                concepts = {}
                for line in stream:
                    group, word, cid = line.rstrip("\n").split("\t")
                    tables[int(group)][word] = concepts.setdefault(cid, cid)
                return tables
    except (OSError, EOFError, ValueError, IndexError, PackageNotFoundError):
        pass
    return _compile_lexicon()


@lru_cache(maxsize=4096)
def _concept(word: str) -> str | None:
    surf, stems = _lexicon()
    if is_arabic(word):
        for v in _ar_variants(word):
            if v in surf:
                return surf[v]
        return None
    f = fold(word)
    if f in surf:
        return surf[f]
    for lang in ("fr", "en"):
        s = stem_lang(word, lang)
        if len(s) >= 4 and s in stems:
            return stems[s]
    return None


def _skeleton_word(word: str) -> str | None:
    from .extract import _skeleton

    s = _skeleton(word)
    return s if len(s) >= 3 else None


def concept_key(label: str) -> str | None:
    words = [w for w in label.replace("&", " ").replace("-", " ").replace("’", " ").replace("'", " ").split()
             if w.strip(".,;:()")]
    words = [w.strip(".,;:()") for w in words]
    if not _lexicon()[0] or len(words) < 2:
        return None
    parts: list[str] = []
    lexical = 0
    for w in words:
        f = fold(w)
        if is_stop(w) or f in _GENERIC or f in ("el", "al", "the", "of", "and", "et", "de", "du", "des"):
            continue
        c = _concept(w)
        if c is not None:
            if c.startswith("_") or c in _GENERIC:
                continue
            parts.append(c)
            lexical += 1
            continue
        if w.isupper() and len(w) <= 6 and not is_arabic(w):
            return None                     # an acronym inside the name: no reliable concept
        sk = _skeleton_word(w)
        if sk is None:
            return None                     # unresolved word: no key rather than a wrong one
        parts.append("~" + sk)
    uniq = sorted(set(parts))
    if lexical == 0 or len(uniq) < 2:
        return None
    return "concept:" + " ".join(uniq)
