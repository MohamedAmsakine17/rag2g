"""LLM-free entity extraction for the graph.

Graph nodes are *normalised keys* so the same thing written differently in two
documents becomes one node:  "2 350 000,00 DH" == "2.350.000,00"  -> amt:2350000.00
                             "+212 6 12 34 56 78" == "06 12 34 56 78" -> tel:612345678

Namespaces: id: amt: date: mail: tel: url: iban: norm: acr: name:
Optional: spaCy NER (fr_core_news_sm/md) adds person/org/place names when installed
and RAG_SPACY_MODEL is set.
"""
from __future__ import annotations

import os
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

from .concepts import _concept, concept_key
from .text import STOPWORD_WORDS, fold, is_stop

# month names, folded (French, English, Arabic Maghreb + Mashriq)
_MONTHS = {"janvier": 1, "fevrier": 2, "mars": 3, "avril": 4, "mai": 5, "juin": 6, "juillet": 7,
           "aout": 8, "septembre": 9, "octobre": 10, "novembre": 11, "decembre": 12,
           "january": 1, "february": 2, "march": 3, "april": 4, "may": 5, "june": 6, "july": 7,
           "august": 8, "september": 9, "october": 10, "november": 11, "december": 12,
           "jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "sept": 9,
           "oct": 10, "nov": 11, "dec": 12,
           "يناير": 1, "فبراير": 2, "مارس": 3, "ابريل": 4, "ماي": 5, "مايو": 5, "يونيو": 6, "يونيه": 6,
           "يوليوز": 7, "يوليو": 7, "غشت": 8, "اغسطس": 8, "شتنبر": 9, "سبتمبر": 9, "اكتوبر": 10,
           "نونبر": 11, "نوفمبر": 11, "دجنبر": 12, "ديسمبر": 12,
           "كانون الثاني": 1, "شباط": 2, "اذار": 3, "نيسان": 4, "ايار": 5, "حزيران": 6, "تموز": 7,
           "اب": 8, "ايلول": 9, "تشرين الاول": 10, "تشرين الثاني": 11, "كانون الاول": 12}
_DIGITS = str.maketrans({**{chr(0x0660 + i): str(i) for i in range(10)},
                         **{chr(0x06F0 + i): str(i) for i in range(10)},
                         "\u066B": ",", "\u066C": " "})        # Arabic decimal / thousands separators


def _month_pattern(name: str) -> str:
    """Regex for a folded month name that tolerates accents, hamza forms and ta marbuta."""
    tol = {"a": "[aàâ]", "e": "[eéèê]", "u": "[uûù]", "\u0627": "[\u0627\u0623\u0625\u0622]",
           "\u064A": "[\u064A\u0649]", "\u0647": "[\u0647\u0629]", " ": r"\s+"}
    return "".join(tol.get(c, re.escape(c)) for c in name)


_MONTH_RE = "|".join(_month_pattern(m) for m in sorted(_MONTHS, key=len, reverse=True))

RE_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
RE_URL = re.compile(r"(?:https?://|www\.)[^\s<>\"')]+|\b(?:linkedin\.com|github\.com)/[^\s<>\"')]+", re.I)
RE_IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){3,7}(?:[ ]?[A-Z0-9]{1,4})?\b")
RE_PHONE = re.compile(r"(?<![\w/])(?:\+\d{2,3}[ .]?\d|0\d)(?:[ .-]?\d{2}){4}(?![\w/])")
RE_PHONE_INTL = re.compile(r"(?<![\w/+])\+\d{1,3}[ .-]?(?:\(\d{1,4}\)[ .-]?)?\d{1,4}(?:[ .-]?\d{2,4}){1,4}(?![\w/])")
RE_PHONE_US = re.compile(r"(?<![\w/])(?:\(\d{3}\)[ .-]?|\d{3}[.-])\d{3}[ .-]\d{4}(?![\w/])")
RE_PHONE_LABEL = re.compile(r"(?:\b(?:t[ée]l(?:[ée]phone)?|phone|mobile|mob|gsm|fax|cell)|"
                            r"(?:ال)?(?:هاتف|جوال|فاكس|محمول))\.?\s*:?\s*(\+?\d[\d ().-]{6,20}\d)", re.I)
RE_REF_SLASH = re.compile(r"\b\d{1,4}/[A-Z]{2,}(?:/[A-Z0-9]{2,})*\b")
RE_REF_CODE = re.compile(r"(?<![A-Za-z0-9_])[A-Z][A-Z0-9]{0,7}(?:[-/][A-Z0-9]{1,12}){1,5}\b")
RE_NUMERO = re.compile(r"(?:\b(?:n°|no\.?|num[ée]ro|number|nr\.?|رقم)|#)\s*:?\s*(\d[\d\-/.]{2,20}\d)\b", re.I)
RE_NORM = re.compile(r"\b(?:NM|NF|EN|ISO|IEC|DTU)(?:[ -](?:EN|ISO|IEC|P))?[ -]?\d{2,6}(?:[-.]\d{1,3})?\b")
RE_AMOUNT = re.compile(r"""(?<![\d,.])(
      \d{1,3}(?:[ \u00a0\u202f]\d{3})+(?:[.,]\d{1,2})?    # 2 350 000,00   2 350 000.00
    | \d{1,3}(?:\.\d{3})+(?:,\d{1,2})?                    # 2.350.000,00
    | \d{1,3}(?:,\d{3})+\.\d{1,2}                         # 1,250,000.00
    | \d{1,3}(?:,\d{3}){2,}                               # 1,250,000
    | \d{4,}[.,]\d{1,2}                                    # 1250000,00   1250000.00
    )(?!\d|[.,]\d)""", re.X)
_CUR = r"(?:[$£€]|\b(?:USD|EUR|GBP|MAD|DH|DHS|SAR|AED|CHF|CAD)\b|درهم|ريال|دولار|يورو|دينار)"
RE_AMOUNT_CUR = re.compile(rf"(?:{_CUR}\s?(\d{{1,3}}(?:,\d{{3}})+(?:\.\d{{1,2}})?|\d{{4,}}(?:\.\d{{1,2}})?)"
                           rf"|(?<![\d,.])(\d{{1,3}}(?:,\d{{3}})+(?:\.\d{{1,2}})?)\s?{_CUR})(?!\d|[.,]\d)")
RE_DATE_NUM = re.compile(r"\b(\d{1,2})([/.-])(\d{1,2})\2(\d{4})(?!\d)")
RE_DATE_ISO = re.compile(r"\b(\d{4})([/.-])(\d{1,2})\2(\d{1,2})(?!\d)")
RE_DATE_TXT = re.compile(rf"\b(\d{{1,2}})(?:er|st|nd|rd|th)?\s+(?:of\s+)?({_MONTH_RE})\.?,?\s+(\d{{4}})(?!\d)", re.I)
RE_DATE_MDY = re.compile(rf"\b({_MONTH_RE})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})(?!\d)", re.I)
RE_ACRONYM = re.compile(r"\b[A-Z][A-Z0-9&]{1,7}\b")
_NW = r"[A-ZÀ-Ý][a-zà-ÿ]+(?:-[A-ZÀ-Ý][a-zà-ÿ]+)?"          # Titlecase word
_CW = r"[A-ZÀ-Ý]{2,}"                                       # CAPS word (surnames: EL OUAZZANI)
# names never span a line break: "...SARL\nAdresse" must not become one name
_CONNECT = r"(?:[ \t]+(?:de|du|des|d'|la|le|el|al|ben|bin|ibn|abu|abou|ould|ait|aït|ou|van|von|of|&|et)[ \t]+|[ \t]+)"
RE_NAME = re.compile(rf"\b{_NW}(?:{_CONNECT}(?:{_NW}|{_CW})){{1,4}}\b")
# "EL OUAZZANI Idriss": surname in capitals first (directories, forms)
# ("BEN ACHOUR Mohamed Lamine": up to two given names)
RE_CAPS_FIRST_NAME = re.compile(r"(?<![\w.])((?:[A-Z]{2,12}[ \t]+){1,3})([A-Z][a-z]+(?:-[A-Z][a-z]+)?(?:[ \t][A-Z][a-z]+)?)\b"
                                r"(?![ \t]*[A-Za-z(])")
RE_INITIAL_NAME = re.compile(rf"\b([A-Z])\.[ \t]?((?:{_NW}|{_CW})(?:[ \t]+(?:{_NW}|{_CW}))?)\b")
RE_DEF_ACR = re.compile(r"([^()\n]{3,90}?)\s*\(\s*([A-Z][A-Z0-9]{1,7})\s*\)")

_CONNECTORS = {"de", "du", "des", "d", "la", "le", "les", "l", "et", "&", "of", "the", "and"}
ORG_PREFIXES = {"societe", "ste", "groupe", "groupement", "agence", "entreprise", "entreprises", "compagnie",
                "cie", "etablissements", "ets", "cabinet", "bureau", "office", "offre", "company", "the"}
LEGAL_FORMS = {"sarl", "sa", "sas", "sasu", "snc", "sarlau", "au", "ltd", "inc", "llc", "gmbh", "spa",
               "plc", "corp", "co", "llp", "lp", "bv", "ag", "nv", "limited", "incorporated"}
ORG_WORDS = {"banque", "assurance", "assurances", "mutuelle", "credit", "caisse", "conseil", "ministere",
             "direction", "service", "services", "commune", "region", "province", "universite", "ecole",
             "institut", "centre", "hopital", "nord", "sud", "est", "ouest", "maroc", "france", "royaume",
             "travaux", "reseaux", "infrastructures", "construction", "btp", "industries", "solutions",
             "bank", "insurance", "ministry", "department", "university", "school", "institute", "center",
             "hospital", "north", "south", "east", "west", "group", "holdings", "systems", "technologies",
             "logistics", "consulting", "partners", "international", "engineering", "trading", "energy"}

# capitalised words of titles, roles and headings: a "name" made only of these is not a name
# ("Resident Engineer", "Quarterly Progress Report", "Revised Contract Price")
GENERIC_TITLE_WORDS = set("""report reports progress quarterly monthly weekly annual contract contracts price prices
agreement payment payments certificate interim final meeting minutes notice tender tenders bid bids order orders
variation purchase statement statements resident engineer engineers employer contractor contractors consultant
project projects manager director general conditions particular special technical specification specifications
schedule appendix annex section clause article total amount original revised advance guarantee performance
completion time date works site sites station stations pumping water treatment plant system control unit units
team department division service office committee board authority regional national public private head chief
senior deputy assistant officer coordinator lead key personnel staff item items list register summary
introduction scope background objective objectives description details information letter memo email subject
no number ref reference page table figure chapter part phase lot lots package packages programme program
procurement finance financial legal administration administrative human resources quality safety health
environment environmental operations maintenance supply delivery installation commissioning testing training
cahier prescriptions speciales generales clauses administratives techniques bordereau prix detail estimatif
proces verbal marche marches direction generale technique""".split())

ACRONYM_STOP = set("""DH HT TTC TVA MAD EUR USD PDF NB OK CV PU PV QTE NO LE LA LES DE DU DES ET OU EN AU AUX
UN UNE SUR PAR POUR AVEC DANS II III IV VI VII VIII IX XI XII ID REF RE TOTAL ART ANNEXE ARTICLE LOT
OUI NON NA ND SA SARL SAS AM PM HTML PNG JPG XLSX DOCX ZIP MM CM KM ML KG DN THE AND OF
VAT GBP AED SAR CHF CAD LLC LTD INC PLC CORP CO ATTN TBD FYI NO NR TEL FAX""".split())
NAME_STOP_FIRST = {w.capitalize() for w in STOPWORD_WORDS} | {
    "Article", "Annexe", "Page", "Lot", "Tableau", "Total", "Montant", "Prix", "Date", "Objet", "Fait",
    "Monsieur", "Madame", "Mme", "Mr", "Cher", "Chère", "Dossier", "Pièce", "Pièces", "Bordereau", "Le", "La", "Les",
    # form field labels ("Numéro ICE", "Nom du gestionnaire", "Code BIC" are not names)
    "Numéro", "Numero", "Nom", "Prénom", "Code", "Référence", "Reference", "Identifiant", "Adresse",
    "Téléphone", "Telephone", "Tél", "Tel", "Signature", "Titulaire", "Qualité", "Raison", "Siège",
    # English salutations, titles and form labels
    "Dear", "Mrs", "Ms", "Dr", "Prof", "Sir", "Madam", "Section", "Table", "Appendix", "Annex", "Item",
    "Subject", "Name", "Number", "Address", "Phone", "Email", "Signed", "Amount", "Invoice", "Ref", "Order",
    "Title", "Position", "Contact", "Attention",
    # roles before a name or an organisation ("Managing Director of Atlas Engineering")
    "Managing", "Director", "Manager", "President", "Chairman", "Chairwoman", "Head", "Chief", "Officer",
    "Engineer", "Project", "General", "Senior", "Deputy", "Vice", "Executive", "Directeur", "Directrice",
    "Président", "Présidente", "Gérant", "Gérante", "Ingénieur", "Chef", "Responsable", "Général", "Générale",
    "Adjoint", "Adjointe"}

# Arabic: names follow an honorific, organisations follow a generic org word
_AR_WORD = r"[\u0621-\u064A\u0671\u067E\u0686\u06A4\u06AF\u06A9\u06CC\u0640\u064B-\u0652]+"
RE_AR_PERSON = re.compile(rf"(?<!\w)[وف]?(?:ال|لل|بال)(?:سيدة|سيد|آنسة|سادة|مهندسة|مهندس|دكتورة|دكتور|أستاذة|أستاذ|"
                          rf"استاذة|استاذ|حاجة|حاج)[ \t]+((?:{_AR_WORD})(?:[ \t]+{_AR_WORD}){{0,4}})")
# "شركة الأمل للأشغال" (bare org word + name) / "الوكالة الجهوية للماء" (article: adjectives follow)
RE_AR_ORG = re.compile(rf"(?<!\w)(ال|لل|بال)?(?:شركة|مؤسسة|مقاولة|جمعية|تعاونية|بنك|وكالة)[ \t]+((?:{_AR_WORD})(?:[ \t]+{_AR_WORD}){{0,3}})")
_AR_CONNECT = {fold(w) for w in "بن ابن بنت أبو ابو ولد آيت ايت عبد".split()}
_AR_NAME_END = {fold(w) for w in """مدير المدير مديرة المديرة رئيس الرئيس رئيسة ممثل الممثل ممثلة الممثلة مسؤول
المسؤول مسؤولة المسؤولة بصفته بصفتها المكلف المكلفة مكلف مكلفة عضو نائب كاتب الكاتب المهندس المهندسة الحامل
الحاملة رقم هاتف الهاتف عنوان العنوان ذات ش م المسؤولية المحدودة الكائن الكائنة ومقرها مقرها الموجود
الموجودة الممثلة المتواجد السيد السيدة المهندس المهندسة الدكتور الدكتورة الاستاذ الاستاذة العام""".split()}
_AR_ADJ = ("\u0627\u0644", "\u0644\u0644", "\u0648\u0627\u0644")       # ال لل وال: words that extend an org name


@dataclass(frozen=True)
class Entity:
    key: str
    label: str
    type: str


def _amount_key(s: str) -> str | None:
    """'2 350 000,00' == '2.350.000,00' == '2,350,000.00' == '2350000' -> amt:2350000.00
    (thousands groups always have 3 digits, so a trailing separator + 1-2 digits is decimal)."""
    t = s.replace("\u00a0", " ").replace("\u202f", " ")
    m = re.search(r"[.,](\d{1,2})$", t)
    ip, dp = (t[:m.start()], m.group(1)) if m else (t, "00")
    ip = re.sub(r"[ .,]", "", ip)
    if not ip.isdigit() or len(ip) < 4:          # ignore < 1 000 (too ambiguous)
        return None
    return f"amt:{int(ip)}.{(dp + '00')[:2]}"


def _phone_key(s: str) -> str | None:
    d = re.sub(r"\D", "", s)
    return f"tel:{d[-9:]}" if len(d) >= 9 else None


def extract_regex(text: str, *, through: str | None = None) -> list[Entity]:
    """Stop after a requested field, preserving precedence of overlapping spans."""
    out: list[Entity] = []
    taken: list[tuple[int, int]] = []
    text = text.translate(_DIGITS)                # Arabic-Indic digits: same length, spans unchanged

    def free(a: int, b: int) -> bool:
        return all(b <= x or a >= y for x, y in taken)

    def add(m, key, label, typ, span=True):
        if key:
            out.append(Entity(key, label, typ))
            if span:
                taken.append(m.span())

    for m in RE_EMAIL.finditer(text):
        add(m, "mail:" + m.group(0).lower(), m.group(0), "email")
    if through == "email":
        return out
    for m in RE_URL.finditer(text):
        u = m.group(0).rstrip(".,;:").lower()
        add(m, "url:" + re.sub(r"^(https?://)?(www\.)?", "", u), m.group(0), "url")
    for m in RE_IBAN.finditer(text):
        if free(*m.span()) and sum(c.isdigit() for c in m.group(0)) >= 10:
            add(m, "iban:" + m.group(0).replace(" ", ""), m.group(0), "iban")
    if through == "iban":
        return out
    for m in RE_NORM.finditer(text):
        if free(*m.span()):
            add(m, "norm:" + fold(re.sub(r"\s+", " ", m.group(0))), m.group(0), "norme")
    for m in RE_REF_SLASH.finditer(text):
        if free(*m.span()):
            add(m, "id:" + fold(m.group(0)), m.group(0), "reference")
            parts = m.group(0).split("/")
            if len(parts) >= 3 and len(parts[-1]) == 4 and parts[-1].isdigit():
                # "42/ARIN/2026" is often cited as "42/2026": emit the short form too
                out.append(Entity(f"id:{parts[0]}/{parts[-1]}", m.group(0), "reference"))
    for m in RE_REF_CODE.finditer(text):
        g = m.group(0)
        if free(*m.span()) and any(c.isdigit() for c in g) and any(c.isalpha() for c in g):
            add(m, "id:" + fold(g), g, "reference")
    for m in RE_NUMERO.finditer(text):
        if free(*m.span(1)):
            out.append(Entity("id:" + fold(m.group(1)), m.group(1), "reference"))
            taken.append(m.span(1))
    for m in RE_PHONE_LABEL.finditer(text):
        if free(*m.span(1)) and 8 <= sum(c.isdigit() for c in m.group(1)) <= 15:
            out.append(Entity(_phone_key(m.group(1)), m.group(1), "telephone"))
            taken.append(m.span(1))
    for rx in (RE_PHONE, RE_PHONE_INTL, RE_PHONE_US):
        for m in rx.finditer(text):
            if free(*m.span()) and 8 <= sum(c.isdigit() for c in m.group(0)) <= 15:
                add(m, _phone_key(m.group(0)), m.group(0), "telephone")

    if through == "telephone":
        return out

    def add_date(m, y, mo, d):
        if 1 <= d <= 31 and 1 <= mo <= 12 and 1000 <= y <= 2999 and free(*m.span()):
            add(m, f"date:{y:04d}-{mo:02d}-{d:02d}", m.group(0), "date")

    for m in RE_DATE_ISO.finditer(text):
        add_date(m, int(m.group(1)), int(m.group(3)), int(m.group(4)))
    for m in RE_DATE_NUM.finditer(text):
        d, mo, y = int(m.group(1)), int(m.group(3)), int(m.group(4))
        if mo > 12 >= d:                          # 11/25/2026: US month/day order
            d, mo = mo, d
        add_date(m, y, mo, d)
    for m in RE_DATE_TXT.finditer(text):
        d, mon, y = m.groups()
        add_date(m, int(y), _MONTHS.get(fold(re.sub(r"\s+", " ", mon))) or 0, int(d))
    for m in RE_DATE_MDY.finditer(text):
        mon, d, y = m.groups()
        add_date(m, int(y), _MONTHS.get(fold(re.sub(r"\s+", " ", mon))) or 0, int(d))
    if through == "date":
        return out
    for m in RE_AMOUNT_CUR.finditer(text):
        g = 1 if m.group(1) else 2
        if free(*m.span(g)):
            out.append(Entity(_amount_key(m.group(g)), m.group(g), "montant"))
            taken.append(m.span(g))
    for m in RE_AMOUNT.finditer(text):
        if free(*m.span(1)):
            k = _amount_key(m.group(1))
            if k:
                out.append(Entity(k, m.group(1), "montant"))
                taken.append(m.span(1))
    if through == "montant":
        return out
    for rx, typ in ((RE_AR_PERSON, "nom"), (RE_AR_ORG, "org")):
        for m in rx.finditer(text):
            with_article = typ == "org" and bool(m.group(1))
            words = []
            for w in m.group(rx.groups).split():
                f = fold(w)
                if f in _AR_NAME_END or (is_stop(w) and f not in _AR_CONNECT):
                    break
                if typ == "nom" and f.startswith("\u0648\u0627\u0644"):         # "...العلوي والسيدة"
                    break
                if typ == "org" and (words or with_article) and not f.startswith(_AR_ADJ):
                    break
                words.append(w)
            while words and fold(words[-1]) in _AR_CONNECT:
                words.pop()
            if len(words) >= (2 if typ == "nom" else 1) and len(fold("".join(words))) >= 4:
                out.append(Entity("name:" + fold(" ".join(words)), " ".join(words), typ))
                xk = translit_key(" ".join(words)) if typ == "nom" else None
                if xk:
                    out.append(Entity(xk, " ".join(words), typ))
    for m in RE_ACRONYM.finditer(text):
        g = m.group(0)
        if (free(*m.span()) and g not in ACRONYM_STOP and sum(c.isalpha() for c in g) >= 2
                and not (len(g) > 6 and g.isalpha())):     # long ALL-CAPS words are headings, not acronyms
            add(m, "acr:" + g.lower(), g, "sigle", span=False)
    for m in RE_NAME.finditer(text):
        pre = re.search(r"\b([A-Z])\.\s?$", text[max(0, m.start() - 3):m.start()])
        if pre and not (pre.group(1) == "M" and len(m.group(0).split()) >= 2):
            continue                                      # "K. Ait Lahcen": handled by RE_INITIAL_NAME
                                                          # ("M. Hicham X" = Monsieur + full name: keep)
        words = m.group(0).split()
        while words and (words[-1] in ACRONYM_STOP or words[-1].lower() in _CONNECTORS):
            words.pop()                                   # "Offre TTC" -> "Offre"
        while len(words) > 2 and (words[0] in NAME_STOP_FIRST or words[0].lower() in _CONNECTORS):
            words.pop(0)                                  # "Mme Corinne HAMRANI" -> "Corinne HAMRANI"
        if len(words) < 2 or words[0] in NAME_STOP_FIRST or words[0].lower() in _CONNECTORS \
                or not free(*m.span()):
            continue
        span = " ".join(words)
        core = core_name(span)
        if not core or " " not in core and len(core) < 4:
            continue
        if all(w in GENERIC_TITLE_WORDS for w in core.split()):
            continue
        out.append(Entity("name:" + core, span, "nom"))
        ini = person_initial_key(span)
        if ini:
            out.append(Entity(ini, span, "nom"))
            xk = translit_key(span)
            if xk:
                out.append(Entity(xk, span, "nom"))
    for m in RE_CAPS_FIRST_NAME.finditer(text):
        surname, given = m.group(1).split(), m.group(2)
        if (not free(*m.span()) or given in NAME_STOP_FIRST or any(w in ACRONYM_STOP for w in surname)
                or any(fold(w) in LEGAL_FORMS or fold(w) in GENERIC_TITLE_WORDS for w in surname)):
            continue
        if " " in given:          # a second given name, not "OUED SEBRINE Regional Hospital"
            second = given.split()[1]
            if second in NAME_STOP_FIRST or fold(second) in GENERIC_TITLE_WORDS or _concept(second):
                continue
            out = [e for e in out if e.label != given]          # "Mohamed Lamine" alone was a partial match
        key = fold(given + " " + " ".join(surname))        # same key as "Idriss El Ouazzani"
        out.append(Entity("name:" + key, m.group(0).strip(), "nom"))
        out.append(Entity(f"name:{key[0]} {fold(' '.join(surname))}", m.group(0).strip(), "nom"))
        xk = translit_key(given + " " + " ".join(surname))
        if xk:
            out.append(Entity(xk, m.group(0).strip(), "nom"))
        taken.append(m.span())
    for m in RE_INITIAL_NAME.finditer(text):
        initial, rest = m.groups()
        if initial == "M" and len(rest.split()) >= 2:      # "M. Hicham EL OUAZZANI" = Monsieur + full name
            continue
        if rest.split()[0] in NAME_STOP_FIRST:
            continue
        out.append(Entity(f"name:{initial.lower()} {fold(rest)}", m.group(0), "nom"))
    # CAPS surnames ("Karim AIT LAHCEN") are not acronyms
    name_words = {w for e in out if e.key.startswith("name:") for w in e.key[5:].split()}
    out = [e for e in out if not (e.key.startswith("acr:") and e.key[4:] in name_words)]
    # translated organisation names share a concept key across languages (concepts.py)
    seen = {e.key for e in out}
    people = {e.label for e in out if e.key.startswith("xlit:")}   # person names: not organisations
    for e in list(out):
        if e.key.startswith("name:") and e.type in ("nom", "org") and e.label not in people:
            ck = concept_key(e.label)
            if ck and ck not in seen:
                seen.add(ck)
                out.append(Entity(ck, e.label, e.type))
    return out


# --------------------------------------------------- cross-script person names
# A consonant skeleton that Arabic and Latin spellings of a name share: vowels, و ي ا ع ء and
# the article are dropped, sound classes merged, doubled letters collapsed:
#   "Ahmed Bouziane" == "أحمد بوزيان" -> xlit:bzn hmd     "EL OUAZZANI Idriss" == "إدريس الوزاني"
_AR_SKEL = {"ب": "b", "ت": "t", "ث": "t", "ج": "j", "ح": "h", "خ": "k", "د": "d", "ذ": "d", "ر": "r", "ز": "z",
            "س": "s", "ش": "s", "ص": "s", "ض": "d", "ط": "t", "ظ": "z", "غ": "g", "ف": "f", "ق": "k", "ك": "k",
            "ل": "l", "م": "m", "ن": "n", "ه": "h", "پ": "b", "ڤ": "f", "گ": "g", "چ": "s"}
_LAT_DIGRAPHS = (("sch", "s"), ("tch", "s"), ("dj", "j"), ("ch", "s"), ("sh", "s"), ("kh", "k"), ("gh", "g"),
                 ("th", "t"), ("ph", "f"), ("dh", "d"), ("ck", "k"), ("qu", "k"))
_LAT_SKEL = {"c": "k", "q": "k", "x": "ks", "v": "f", "p": "b"}
_ARTICLES = {"el", "al", "le", "la", "ال"}


@lru_cache(maxsize=4096)
def _skeleton(word: str) -> str:
    w = fold(word)
    if not w:
        return ""
    if "\u0621" <= w[0] <= "\u064A":
        if w.startswith("ال") and len(w) > 3:
            w = w[2:]
        out = "".join(_AR_SKEL.get(ch, "") for ch in w)
    else:
        w = re.sub(r"^(?:el|al)-", "", w)
        for a, b in _LAT_DIGRAPHS:
            w = w.replace(a, b)
        out = "".join(_LAT_SKEL.get(ch, ch) for ch in w if ch.isalpha() and ch not in "aeiouyw")
    out = re.sub(r"(.)\1+", r"\1", out)
    return out[:-1] if len(out) > 1 and out.endswith("h") else out          # final ة / -ah


def translit_key(name: str) -> str | None:
    """'xlit:' key of a person name, comparable across Arabic and Latin script (None if too short)."""
    words = [w for w in re.split(r"[\s'’]+", name.strip()) if w and fold(w) not in _ARTICLES]
    merged: list[str] = []
    for w in words:                                    # "عبد الله" is one name: Abdellah
        if merged and fold(merged[-1]) == "عبد":
            merged[-1] += w[2:] if w.startswith("ال") else w
        else:
            merged.append(w)
    skel = sorted(s for s in map(_skeleton, merged) if s)
    if len(skel) < 2 or sum(map(len, skel)) < 5:
        return None
    return "xlit:" + " ".join(skel)


def core_name(span: str) -> str:
    """Normalised core of a proper name: no connectors, no generic org prefix, no legal form.
    'Société Nord Travaux & Réseaux SARL' -> 'nord travaux reseaux'"""
    toks = [t for t in re.split(r"[\s'’\-]+", fold(span)) if t and t not in _CONNECTORS]
    while toks and toks[0] in ORG_PREFIXES:
        toks.pop(0)
    while toks and toks[-1] in LEGAL_FORMS:
        toks.pop()
    return " ".join(toks)


def person_initial_key(span: str) -> str | None:
    """'Salma Benjelloun' / 'Karim AIT LAHCEN' -> 'name:s benjelloun' / 'name:k ait lahcen'.
    Only for person-looking names (no org prefix / legal form, 2-4 words)."""
    if "&" in span or " et " in span:
        return None
    toks = fold(span).split()
    if not 2 <= len(toks) <= 4 or any(t in ORG_PREFIXES or t in LEGAL_FORMS or t in ORG_WORDS for t in toks):
        return None
    if span.split()[0].isupper():                       # starts with CAPS word: not "Firstname Lastname"
        return None
    return f"name:{toks[0][0]} {' '.join(toks[1:])}"


def _initials(words: list[str]) -> str:
    return "".join(w[0] for w in words if w and w not in _CONNECTORS).upper()


def extract_aliases(text: str) -> list[tuple[str, str]]:
    """Definitional acronyms 'Long Name (ACR)' -> [('name:<core>', 'acr:<acr>')]."""
    pairs = []
    for m in RE_DEF_ACR.finditer(text):
        before, acr = m.group(1), m.group(2)
        names = list(RE_NAME.finditer(before))
        if not names:
            continue
        span = names[-1].group(0)
        words = [w for w in re.split(r"[\s'’\-]+", fold(span)) if w]
        while words and words[-1] in LEGAL_FORMS:
            words.pop()
        # try the trailing k significant words of the span, with and without org prefix
        sig = [w for w in words if w not in _CONNECTORS]
        for k in range(len(sig), 0, -1):
            cand = sig[-k:]
            if _initials(cand) == acr:
                core = core_name(" ".join(cand))
                if core:
                    pairs.append(("name:" + core, "acr:" + acr.lower()))
                break
    return pairs


class EntityExtractor:
    """regex always; spaCy NER on top when RAG_SPACY_MODEL names an installed model."""

    def __init__(self, spacy_model: str | None = None):
        self.nlp = None
        name = spacy_model if spacy_model is not None else os.environ.get("RAG_SPACY_MODEL", "")
        if name:
            import spacy
            self.nlp = spacy.load(name, disable=["parser", "lemmatizer", "tagger", "morphologizer",
                                                 "attribute_ruler", "senter"])

    def extract(self, text: str) -> Counter:
        """Counter of Entity -> term frequency in `text`."""
        ents = extract_regex(text)
        if self.nlp is not None:
            for e in self.nlp(text[:20000]).ents:
                lab = e.text.strip()
                if len(lab) < 3 or lab.split()[0] in NAME_STOP_FIRST and len(lab.split()) == 1:
                    continue
                ents.append(Entity("name:" + fold(lab), lab, e.label_.lower()))
        return Counter(ents)

    def extract_many(self, texts: list[str]) -> list[Counter]:
        if self.nlp is None:
            return [self.extract(t) for t in texts]
        out = []
        for t, doc in zip(texts, self.nlp.pipe((t[:20000] for t in texts), batch_size=32)):
            ents = extract_regex(t)
            for e in doc.ents:
                lab = e.text.strip()
                if len(lab) < 3:
                    continue
                ents.append(Entity("name:" + fold(lab), lab, e.label_.lower()))
            out.append(Counter(ents))
        return out


# --------------------------------------------------- names written without a cue
_NAME_TYPES = ("nom", "per", "org")
_WORDS = re.compile(r"[^\W\d_]+(?:['’\-][^\W\d_]+)*")


def name_ngram_keys(text: str, max_n: int = 4, concept_n: int = 0) -> list[str]:
    """Keys a 2-4 word span WOULD have if it were a known name: lets a question or an Arabic
    passage that writes a name bare ("هاتف أحمد بوزيان", "ahmed bouziane phone") hit the name
    entity another document introduced with a title or capitals. Look them up; never emit."""
    words = _WORDS.findall(text)
    keys: dict[str, None] = {}
    for n in range(2, concept_n + 1):          # translated organisation names (concepts.py)
        for i in range(len(words) - n + 1):
            win = words[i:i + n]
            if is_stop(win[0]) or is_stop(win[-1]):
                continue
            ck = concept_key(" ".join(win))
            if ck:
                keys[ck] = None
    for n in range(2, max_n + 1):
        for i in range(len(words) - n + 1):
            win = words[i:i + n]
            if is_stop(win[0]) or is_stop(win[-1]):
                continue
            variants = [win]
            if fold(win[0])[:1] in ("\u0648", "\u0628", "\u0644", "\u0641") and len(win[0]) > 3 \
                    and "\u0600" <= win[0][0] <= "\u06FF":
                variants.append([win[0][1:]] + win[1:])          # لأحمد بوزيان -> أحمد بوزيان
            for v in variants:
                span = " ".join(v)
                if "\u0600" <= v[0][0] <= "\u06FF":
                    keys["name:" + fold(span)] = None
                else:
                    core = core_name(span)
                    if core:
                        keys["name:" + core] = None
                xk = translit_key(span)
                if xk:
                    keys[xk] = None
    return list(keys)


def extract_bilingual_aliases(text: str) -> list[tuple[str, str]]:
    """A line (or table row) holding one Latin and one Arabic name of the same kind names
    the same thing twice: "Atlas Grands Travaux S.A. / شركة الأطلس للأشغال الكبرى",
    "Blue Rose Water Technologies | شركة الورد الأزرق". Translated names get linked."""
    pairs = []
    for line in text.split("\n"):
        if not (re.search(r"[\u0621-\u064A]", line) and re.search(r"[A-Za-z]{3}", line)):
            continue
        ents = extract_regex(line)
        people = {e.label for e in ents if re.match(r"name:\w ", e.key)}   # labels that got an initial key
        lat_org, lat_per, ar_org, ar_per = set(), set(), set(), set()
        for e in ents:
            if not e.key.startswith("name:") or re.match(r"name:\w ", e.key):
                continue
            if re.match(r"name:[\u0621-\u064A]", e.key):
                (ar_org if e.type == "org" else ar_per).add(e.key)
            else:
                (lat_per if e.label in people else lat_org).add(e.key)
        if len(lat_org) == 1 and len(ar_org) == 1:
            pairs.append((next(iter(lat_org)), next(iter(ar_org))))
        if len(lat_per) == 1 and len(ar_per) == 1:
            pairs.append((next(iter(lat_per)), next(iter(ar_per))))
    return pairs
