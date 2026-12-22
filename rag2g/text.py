"""Lexical normalisation for BM25 (SQLite FTS5) in French, English and Arabic.

FTS5 has no stemmers for these languages, so documents and queries are stemmed in Python
and stored pre-stemmed; FTS5 then only splits on whitespace (unicode61 remove_diacritics 2).

* Latin script: Snowball French or English, chosen per chunk from its function words and
  accents (falling back to the document's language). A query cannot be trusted to be in
  the language of the answer, so each query word is searched under BOTH stems.
* Arabic script: orthographic normalisation (hamza/madda on alef, alef wasla, ta marbuta,
  alif maqsura, tatweel, harakat, Arabic-Indic digits) + the Light10 light stemmer
  (Larkey et al.), the usual strong baseline for Arabic retrieval. Attached "و" (and),
  "ب" (with) and "ل" (for) are ambiguous ("وزارة" is a word, "وتاريخ" is "and date"), so
  such words are indexed and searched under both readings.
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

import snowballstemmer

TEXT_FORMAT = "2"          # bump when stems change: collections indexed earlier should be re-ingested

_STEMMERS = {"fr": snowballstemmer.stemmer("french"), "en": snowballstemmer.stemmer("english")}

# Arabic letters and marks (not its digits or punctuation, which tokenise like Latin ones)
_AR = "\u0610-\u061A\u0620-\u065F\u066E-\u06D3\u06D5-\u06EF\u06FA-\u06FF\u0750-\u077F\u08A0-\u08FF\uFB50-\uFDFF\uFE70-\uFEFC"
_WORD = re.compile(rf"[{_AR}]+|[^\W{_AR}]+")
_PLAIN_WORD = re.compile(r"\w+")
_AR_CHAR = re.compile(rf"[{_AR}]")
_LATIN_WORD = re.compile(rf"[^\W\d_{_AR}]+")
_FR_ACCENT = re.compile(r"[éèêàçùûôîëïœâ]")

_FOLD = str.maketrans({
    "\u2019": "'", "\u00a0": " ", "\u202f": " ",
    "\u0671": "\u0627",                       # alef wasla -> alef
    "\u0649": "\u064A",                       # alif maqsura -> ya
    "\u0629": "\u0647",                       # ta marbuta -> ha
    "\u06CC": "\u064A", "\u06A9": "\u0643",   # Persian ya / keheh
    "\u0640": None,                           # tatweel
    **{chr(0x0660 + i): str(i) for i in range(10)},     # Arabic-Indic digits
    **{chr(0x06F0 + i): str(i) for i in range(10)},     # Persian digits
})

_FR_STOP = """
a à au aux avec ce ces cet cette c d dans de des du elle elles en et eux il ils je j la le les leur leurs lui
l m ma mais me même mes moi mon n ne nos notre nous on ou où par pas pour qu que qui s sa se ses son sur
ta te tes toi ton tu un une vos votre vous y été être avoir ont est sont était sera ai as avons avez
quel quelle quels quelles quoi comment combien pourquoi quand lequel laquelle lesquels dont
ceci cela ça celui celle ceux celles chaque tout tous toute toutes autre autres
donne donner indique indiquer liste lister fais faire peux peut doit dois selon
""".split()
_EN_STOP = """
the of and or to in on for is are was were be been being what which who whom whose how when where why
does do did done with by from at an this that these those it its as into than then there their they them
he she his her him we our us you your i me my not no can could would should will shall might must has have
had having about any all each other such only also both if so too very just over under after before
between during through upon per via t s please give list show tell find
""".split()
_AR_STOP = """
في من الى إلى على عن مع هذا هذه ذلك تلك هذان هاتان هؤلاء أولئك التي الذي الذين اللذان اللتان اللواتي
هو هي هم هن هما أنا نحن أنت أنتم كان كانت كانوا يكون تكون أن إن أو ثم لا لم لن ما ماذا متى كيف كم أين
أي أية هل قد كل بعض غير بين عند لدى حتى إذا إذ لكن بل منذ خلال حول ضد نحو عبر لقد كما أيضا فقط ذات
لماذا ليس ليست مثل دون سوى عليه عليها فيه فيها منه منها له لها لهم به بها إلا أما أنه أنها بأن لأن كذلك
هناك هنا تم يتم حيث عندما و ف ب ل ك اذكر حدد أعط أعطني اشرح وضح
""".split()

# raw (accented, cased-as-written) Latin function words, for the name extractor
STOPWORD_WORDS = frozenset(_FR_STOP + _EN_STOP)


_TRANSLATED = re.compile("[" + re.escape("".join(map(chr, _FOLD))) + "]")
_MARKS = re.compile("[" + "".join(chr(i) for i in range(0x700) if unicodedata.combining(chr(i))) + "]+")
_OTHER_SCRIPT = re.compile(r"[^\x00-\u06ff\u2000-\u206f\u20ac]")


def fold(s: str) -> str:
    """lowercase, strip diacritics (Latin accents, Arabic harakat and hamza/madda on
    alef/waw/ya), unify Arabic letter variants, Arabic-Indic digits -> ASCII."""
    if s.isascii():
        return s.lower()
    if _TRANSLATED.search(s):
        s = s.translate(_FOLD)
    s = unicodedata.normalize("NFKD", s.lower())
    if _OTHER_SCRIPT.search(s):
        return "".join(ch for ch in s if not unicodedata.combining(ch)).translate(_FOLD)
    s = _MARKS.sub("", s)
    return s.translate(_FOLD) if _TRANSLATED.search(s) else s


STOPWORDS = frozenset(fold(w) for w in _FR_STOP + _EN_STOP + _AR_STOP)

_FR_MARK = frozenset("le la les des du de et est une un pour dans par sur au aux avec ce cette qui que sont "
                     "ces sa ses leur nous vous il elle ne pas en".split())
_FR_ELISION = re.compile(r"\b(?:[ldjLDJ]|qu|Qu)['\u2019][^\W\d_]")      # l'offre, d'un, qu'il
_EN_MARK = frozenset("the of and to is are was were for with by from at this that these which who what be "
                     "been has have had it its will shall as not into any all our your their they we you he "
                     "she his her in".split())


def is_arabic(s: str) -> bool:
    return bool(s) and bool(_AR_CHAR.match(s[0]))


def is_stop(token: str) -> bool:
    f = fold(token)
    if f in STOPWORDS:
        return True
    # Arabic clitic conjunction + function word: "وفي", "ومن", "فإن"
    return len(f) > 2 and f[0] in "\u0648\u0641" and is_arabic(f) and f[1:] in STOPWORDS


def latin_lang(text: str, max_words: int = 5000) -> str | None:
    """'fr' or 'en' from function words and French accents; None when unclear."""
    fr = en = 0
    for i, m in enumerate(_LATIN_WORD.finditer(text)):
        if i >= max_words:
            break
        t = m.group(0).lower()
        if t in _FR_MARK:
            fr += 1
        elif t in _EN_MARK:
            en += 1
        if _FR_ACCENT.search(t):
            fr += 1
    fr += len(_FR_ELISION.findall(text[:50000]))
    if fr + en < 3:
        return None
    if fr >= 2 * en:
        return "fr"
    if en >= 2 * fr:
        return "en"
    return None


def detect_lang(text: str) -> str | None:
    """Dominant language of a text: 'ar', 'fr', 'en' or None."""
    sample = text[:20000]
    ar = len(_AR_CHAR.findall(sample))
    latin = sum(len(m.group(0)) for m in _LATIN_WORD.finditer(sample))
    if ar and ar >= latin:
        return "ar"
    return latin_lang(sample)


# ---------------------------------------------------------------- Arabic light stemming
_AR_ARTICLES = ("\u0648\u0627\u0644", "\u0628\u0627\u0644", "\u0643\u0627\u0644", "\u0641\u0627\u0644",
                "\u0644\u0644", "\u0627\u0644")                       # وال بال كال فال لل ال
_AR_SUFFIXES = ("\u0647\u0627", "\u0627\u0646", "\u0627\u062A", "\u0648\u0646", "\u064A\u0646",
                "\u064A\u0647", "\u0647", "\u064A")                   # ها ان ات ون ين يه(ية) ه(ة) ي
_WAW, _BA, _LAM = "\u0648", "\u0628", "\u0644"


def _ar_core(w: str) -> str:
    """Light10 without the leading-waw step: one article, then each suffix once in order."""
    for p in _AR_ARTICLES:
        if w.startswith(p) and len(w) - len(p) >= 2:
            w = w[len(p):]
            break
    for s in _AR_SUFFIXES:
        if len(w) - len(s) >= 2 and w.endswith(s):
            w = w[:-len(s)]
    return w


@lru_cache(maxsize=8192)
def _ar_forms(w: str) -> tuple[str, ...]:
    """Stems of a folded Arabic word under every reading of its attached و / ب / ل."""
    readings = [w]
    if len(w) >= 4 and w[0] == _WAW:
        readings.append(w[1:])
    for r in list(readings):
        if len(r) >= 5 and r[0] in (_BA, _LAM) and not r.startswith(("\u0644\u0644", "\u0628\u0627\u0644")):
            readings.append(r[1:])
    out = dict.fromkeys(_ar_core(r) for r in readings)
    return tuple(s for s in out if s)


def _ar_stem(w: str) -> str:
    """Light10: drop a leading و when 3+ letters remain, then article and suffixes."""
    if len(w) >= 4 and w[0] == _WAW:
        w = w[1:]
    return _ar_core(w)


# ---------------------------------------------------------------- stems
@lru_cache(maxsize=32768)
def stem_lang(word: str, lang: str = "fr") -> str:
    w = word.lower()
    if w.isdigit() or len(w) <= 2 or any(ch.isdigit() for ch in w):
        return fold(w)
    if is_arabic(w):
        return _ar_stem(fold(w))
    # (folding accents before stemming was tried: it makes accent-less questions hit the same
    # stems, but cost a held-out question and gained nothing measurable; the dense side is
    # where accent-less questions lose)
    return fold(_STEMMERS.get(lang, _STEMMERS["fr"]).stemWord(w))


def stem(word: str) -> str:
    """One canonical stem per word (French rules for Latin script): used where both sides
    are stemmed by this same function (graph linking, bridge line matching)."""
    return stem_lang(word, "fr")


@lru_cache(maxsize=16384)
def index_forms(word: str, lang: str = "fr") -> tuple[str, ...]:
    """Terms a document word is indexed under."""
    if is_arabic(word):
        f = fold(word)
        return _ar_forms(f) if len(f) > 2 else (f,)
    return (stem_lang(word, lang),)


@lru_cache(maxsize=4096)
def query_forms(word: str) -> tuple[str, ...]:
    """Terms a query word is searched under: both Latin stems, every Arabic reading."""
    if is_arabic(word):
        return index_forms(word)
    return tuple(dict.fromkeys((stem_lang(word, "fr"), stem_lang(word, "en"))))


def tokens(s: str) -> list[str]:
    """Words; Arabic runs are split from adjacent Latin letters and digits ("رقم12")."""
    s = unicodedata.normalize("NFKC", s)
    return (_PLAIN_WORD if s.isascii() or not _AR_CHAR.search(s) else _WORD).findall(s)


def stem_text(s: str, lang: str | None = None) -> str:
    """Text as stored in the FTS5 column. lang: language of the Latin words ('fr'/'en');
    detected from `s` when not given."""
    lang = lang or latin_lang(s) or "fr"
    return " ".join(f for t in tokens(s) for f in index_forms(t, lang))


_IDLIKE = re.compile(rf"[^\W{_AR}]+(?:[-/.][^\W{_AR}]+)+")       # Latin/digit IDs only ("وPS-4" -> PS-4)


def fts_query(q: str, max_terms: int = 32, skip: set[str] | frozenset = frozenset(),
              extra: dict[str, list[str]] | None = None) -> str | None:
    """OR-query of stemmed content words + phrase queries for ID-like tokens.

    FTS5 joins bare terms with AND, which kills recall on natural questions, so
    every term is quoted and OR-ed; bm25() still rewards documents matching more.
    skip: terms to leave out (in more than half of the chunks, BM25 gives them no weight anyway).
    extra: index terms to add for a question word (spelling corrections), keyed by the word.
    """
    parts: list[str] = []
    seen: set[str] = set()

    def add(term: str) -> None:
        if term and term not in seen and term not in skip:
            seen.add(term)
            parts.append(f'"{term}"')

    for m in _IDLIKE.finditer(q):                     # EX-007, 17/ARIN/2026, NM EN 1401-1
        toks = tokens(m.group(0))
        if len(toks) > 1:
            for lang in ("fr", "en"):
                add(" ".join(index_forms(t, lang)[0] for t in toks))
    for t in tokens(q):
        if is_stop(t):
            continue
        for f in query_forms(t):
            add(f)
        for f in (extra or {}).get(t, ()):
            add(f)
        if len(parts) >= max_terms:
            break
    return " OR ".join(parts) if parts else None


def label_terms(label: str) -> str:
    """An entity label as stored in the entity FTS5 index: every query form of every word,
    so a question in any of the three languages can find it."""
    return " ".join(f for t in tokens(label) for f in query_forms(t))


def query_word_forms(q: str) -> list[tuple[str, ...]]:
    """The searchable forms of each content word of a query (one tuple per word)."""
    out, seen = [], set()
    for t in tokens(q):
        if is_stop(t):
            continue
        forms = query_forms(t)
        if forms and forms not in seen:
            seen.add(forms)
            out.append(forms)
    return out


def chunk_lang(text: str, default: str | None = None) -> str | None:
    """Language of a passage for cross-language scoring: 'ar', 'fr', 'en', or 'mixed' when both
    scripts hold a real share of it (a bilingual passage can match a question in either)."""
    sample = text[:20000]
    ar = len(_AR_CHAR.findall(sample))
    latin = sum(len(m.group(0)) for m in _LATIN_WORD.finditer(sample))
    if ar + latin == 0:
        return default
    share = ar / (ar + latin)
    if 0.15 <= share <= 0.85:
        return "mixed"
    if share > 0.85:
        return "ar"
    return latin_lang(sample) or (default if default in ("fr", "en") else None)


def edit_distance(a: str, b: str, limit: int = 2) -> int:
    """Damerau-Levenshtein (adjacent transpositions), stopping early above `limit`."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev2, prev = None, list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
            if prev2 is not None and i > 1 and j > 1 and ca == b[j - 2] and a[i - 2] == cb:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        if min(cur) > limit:
            return limit + 1
        prev2, prev = prev, cur
    return prev[-1]
