"""Regression tests (run: python -m pytest tests -q   or   python tests/test_rag2g.py)."""
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rag2g.chunking import chunk_blocks  # noqa: E402
from rag2g.engine import QueryOptions, _fuse, default_engine  # noqa: E402
from rag2g.extract import extract_aliases, extract_regex  # noqa: E402
from rag2g.parsing import parse  # noqa: E402
from rag2g.text import fts_query  # noqa: E402


def keys(text):
    return {e.key for e in extract_regex(text)}


def test_amounts_and_phones_normalise_across_notations():
    assert "amt:2350000.00" in keys("Montant : 2 350 000,00 DH")
    assert "amt:2350000.00" in keys("مبلغ الصفقة : 2.350.000,00")
    assert keys("+212 6 12 34 56 78") & keys("06 12 34 56 78") == {"tel:612345678"}


def test_references_dates_norms():
    k = keys("AO n° 17/ARIN/2026, exigence EX-007, norme NM EN 1401-1, le 15 janvier 2027 et le 12/11/2026")
    assert {"id:17/arin/2026", "id:ex-007", "norm:nm en 1401-1", "date:2027-01-15", "date:2026-11-12"} <= k


def test_names_do_not_cross_line_breaks():
    k = keys("Agissant pour : Nord Travaux & Réseaux SARL\nAdresse du domicile élu")
    assert "name:nord travaux reseaux" in k
    assert not any("adresse" in x for x in k)


def test_person_initials_and_titles():
    assert "name:s benjelloun" in keys("Salma Benjelloun - Gérante") & keys("Assigné : S. Benjelloun")
    k = keys("M. Hicham EL OUAZZANI ; Mme Corinne HAMRANI")
    assert {"name:hicham el ouazzani", "name:corinne hamrani"} <= k
    assert "acr:el" not in k                     # CAPS surname is not an acronym


def test_definitional_acronyms():
    assert ("name:nord travaux reseaux", "acr:sntr") in extract_aliases(
        "Offre de Société Nord Travaux & Réseaux SARL (SNTR)")
    assert ("name:regionale infrastructures nord", "acr:arin") in extract_aliases(
        "Agence Régionale des Infrastructures du Nord (ARIN)")


def test_fts_query_is_or_with_id_phrases():
    q = fts_query("Quelle est la priorité de l'exigence EX-007 ?")
    assert '"ex 007"' in q and " OR " in q and '"quel"' not in q


def test_score_fusion_keeps_dominant_exact_hit_in_top_k():
    # chunk 1 tops BM25 by a wide margin (exact ID match) but is absent from the dense list;
    # chunks 2-5 are mediocre in both lists. RRF ranks chunk 1 *last* of the five (the L05 miss);
    # score fusion keeps it near the top.
    lists = {"bm25": [(1, 9.5), (2, 2.6), (3, 2.5), (4, 2.4), (5, 2.3)],
             "dense": [(2, 0.80), (3, 0.79), (4, 0.78), (5, 0.77), (6, 0.60)]}
    w = {"bm25": 1, "dense": 1}
    rank = lambda f: sorted(f, key=f.get, reverse=True).index(1) + 1  # noqa: E731
    assert rank(_fuse(lists, w, "rrf")) == 5
    assert rank(_fuse(lists, w, "score")) <= 2


def test_markdown_ocr_tables_and_pages():
    md = "<!-- page:1 -->\n# Titre\nTexte.\n<!-- page:2 -->\n<table><tr><th>A</th><th>B</th></tr><tr><td>1</td><td>2</td></tr></table>"
    blocks = list(parse("x.md", md.encode()))
    assert [b.kind for b in blocks] == ["heading", "text", "table"]
    assert blocks[2].page == 2 and blocks[2].header == ["A", "B"] and blocks[2].rows == [["1", "2"]]
    chunks = list(chunk_blocks(blocks, "Doc"))
    assert chunks[-1].text.startswith("A | B") and chunks[-1].context == "Doc > Titre"


def test_packaged_lexicon():
    from rag2g.concepts import LEXICON, concept_key

    assert LEXICON.is_file()
    assert concept_key("Blue Valley Water") == concept_key("Eaux de la Vallée Bleue") is not None


def test_table_continuations_preserve_cells_pages_and_headers():
    from rag2g.chunking import MAX_CHARS
    from rag2g.parsing import Block

    row = ["ID-007", "x" * (2 * MAX_CHARS) + "ENDMARK", "8080"]
    blocks = [Block("table", "", page=7, header=["ID", "Description", "Port"], rows=[row]),
              Block("heading", "New section", level=1),
              Block("table", "", page=8, rows=[["A", "B", "C"]])]
    chunks = list(chunk_blocks(blocks, "Doc"))
    assert chunks[-1].text == "A | B | C"
    restored = ["", "", ""]
    for i, chunk in enumerate(chunks[:-1]):
        assert chunk.ordinal == i and chunk.page_start == chunk.page_end == 7
        header, body = chunk.text.split("\n", 1)
        assert header == "ID | Description | Port" and len(body) <= MAX_CHARS
        for j, value in enumerate(body.split(" | ")):
            restored[j] += value
    assert restored == row


def test_overlap_keeps_original_page():
    from rag2g.parsing import Block

    blocks = [Block("text", "a" * 1000 + ". Final sentence.", page=1),
              Block("text", "b" * 250, page=2)]
    second = list(chunk_blocks(blocks, "Doc"))[1]
    assert second.text.startswith("Final sentence.")
    assert (second.page_start, second.page_end) == (1, 2)


def test_reserved_bridge_respects_diversity_and_filter():
    from types import SimpleNamespace
    from rag2g.engine import _reserve_bridge

    rows = {i: SimpleNamespace(doc_key=key) for i, key in enumerate("ABCADC")}
    opts = QueryOptions(top_k=3, max_per_doc=1)
    top = [0, 1, 2]
    assert _reserve_bridge(top, [3], rows, None, opts) == top
    assert _reserve_bridge(top, [3, 4], rows, None, opts) == [0, 1, 4]
    assert _reserve_bridge(top, [4, 5], rows, {"A", "B", "C"}, opts) == [0, 1, 5]
    assert _reserve_bridge(top[:2], [3], rows, None, opts) == top[:2]
    opts.max_per_doc = 0
    assert _reserve_bridge(top, [3], rows, None, opts) == [0, 1, 3]


def test_overview_lifetime_and_collection_validation():
    with tempfile.TemporaryDirectory() as tmp:
        eng = default_engine(tmp)
        for text in ("alpha documentation.", "beta documentation."):
            assert eng.ingest("t", "c", "file.txt", text.encode()).status == "indexed"
            snapshot = eng.overview("t", "c")
            assert snapshot["topics"][0]["examples"][0]["text"] == text
            snapshot["topics"].clear()
            assert eng.overview("t", "c")["topics"]
            assert eng.drop_collection("t", "c")
        for operation in (lambda: eng.list_collections("bad/name"),
                          lambda: eng.drop_collection("t", "bad/name")):
            try:
                operation()
            except ValueError:
                continue
            raise AssertionError("invalid collection path accepted")


def test_end_to_end_ingest_replace_delete_query():
    tmp = Path(tempfile.mkdtemp())
    try:
        eng = default_engine(tmp)
        doc1 = ("# Déclaration\nNom du signataire : Salma Benjelloun - Gérante de Nord Travaux & Réseaux SARL.\n"
                "Numéro ICE : 001525836000078.").encode()
        doc2 = ("# Courrier\nSuite à la visite, les regards R14 à R19 présentent des fissures.\n"
                "Merci de me rappeler au 06 61 23 47 90.\nSalma Benjelloun").encode()
        assert eng.ingest("t", "c", "decl.md", doc1).status == "indexed"
        assert eng.ingest("t", "c", "lettre.md", doc2).status == "indexed"
        assert eng.ingest("t", "c", "lettre.md", doc2).status == "unchanged"
        r = eng.query("t", "c", "Quel est le numéro ICE ?", QueryOptions(top_k=2))
        assert "001525836000078" in r["chunks"][0]["text"]
        assert any(e["label"] == "Salma Benjelloun" for e in
                   eng.query("t", "c", "Que demande Salma Benjelloun ?")["entities"])
        # replace: new content, same key
        assert eng.ingest("t", "c", "lettre.md", b"# Courrier\nAucune fissure.").status == "indexed"
        assert len(eng.collection("t", "c").documents()) == 2
        # delete removes chunks and orphan entities
        col = eng.collection("t", "c")
        assert col.delete_document("decl.md")
        assert col.stats()["documents"] == 1
        assert not col.entities_by_keys(["acr:ice"])
        assert eng.query("t", "other", "x")["error"] == "collection not found"
        for c in list(eng._open.values()):
            c.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)



def test_answer_type_comes_from_the_words_after_the_interrogative():
    from rag2g.bridge import answer_types
    assert answer_types("Quel est le numéro de téléphone de la gérante de SNTR ?") == {"telephone"}
    assert answer_types("Quelles anomalies sont assignées à la gérante de X ?") == set()     # not a name
    assert answer_types("À combien la gérante estime-t-elle le coût des reprises ?") == {"montant"}
    assert answer_types("Combien d'années d'expérience a le responsable ?") == set()
    assert "nom" in answer_types("Qui préside la commission ?")
    assert answer_types("Donne-moi le téléphone de la gérante") == {"telephone"}           # imperative


def test_short_line_before_a_table_is_its_caption():
    md = ("# Suivi\nAnomalies du projet X (8)\n<table><tr><th>ID</th><th>Assigné</th></tr>"
          "<tr><td>BT-1</td><td>S. B</td></tr></table>")
    chunks = list(chunk_blocks(parse("x.md", md.encode()), "Doc"))
    assert [c.kind for c in chunks] == ["table"]                  # no one-line chunk left behind
    assert chunks[0].context == "Doc > Suivi > Anomalies du projet X (8)"


def test_bridge_follows_a_label_line_to_its_value_line():
    from rag2g.bridge import find_bridges, rank_hop2
    from rag2g.store import ChunkRow
    pv = ChunkRow(1, "07", "pv.md", 0, "PV", "Le Président de la commission\nM. Hicham EL OUAZZANI", "text", 1, 1)
    q = "Combien demande le courrier adressé au président de la commission ?"
    b = find_bridges(q, set(), [(pv, 1.0)], {})
    assert "name:hicham el ouazzani" in b and {"president", "commiss"} <= b["name:hicham el ouazzani"][1]
    letter = ChunkRow(2, "22", "lettre.md", 0, "Courrier", "À M. Hicham EL OUAZZANI : reprises 12 450,00 DH", "text", 1, 1)
    other = ChunkRow(3, "09", "att.md", 0, "Attestation", "Président de la commission : M. Hicham EL OUAZZANI", "text", 1, 1)
    cand = {2: b["name:hicham el ouazzani"], 3: b["name:hicham el ouazzani"]}
    ranked = rank_hop2(q, cand, {2: letter, 3: other}, {2: {"montant", "nom"}, 3: {"nom"}}, {},
                       {"montant"}, set())
    assert ranked[0][0] == 2 and ranked[0][2]      # the letter answers the REST of the question


def test_bridge_lines_wrapped_names_nearest_role_and_titles():
    from rag2g.bridge import _ents, find_bridges
    from rag2g.extract import extract_regex
    from rag2g.store import ChunkRow
    # a name split by a PDF line break, matched through an English stem ("chairs" / "chaired")
    pv = ChunkRow(1, "c", "c.pdf", 0, "", "The Grievance Committee is chaired by the agency's social officer, Ms. Salma\n"
                  "BERRADA, and includes two representatives of residents.", "text", 1, 1)
    b = find_bridges("Who chairs the grievance committee?", set(), [(pv, 1.0)], {})
    assert "name:salma berrada" in b, b
    # two signatories on one line: the role word next to each name decides
    line = ("Entre l'Agence, représentée par son Directeur général, M. Nabil El Fassi, d'une part, et la société "
            "Atlas Voirie, titulaire du marché, représentée par sa Directrice générale, Mme Sophie Garnier.")
    b = find_bridges("Qui est la directrice générale de la société titulaire ?", set(),
                     [(ChunkRow(2, "a", "a.md", 0, "", line, "text", 1, 1), 1.0)], {}, max_bridges=20)
    assert b["name:sophie garnier"][0] > b["name:nabil el fassi"][0]
    # a job title glued to a name in a signature cell, a directory surname in capitals first
    assert {e.key for e in _ents("For the Supplier: James Whitfield Regional Sales Director")} >= {"name:james whitfield"}
    assert "name:mohamed lamine ben achour" in {e.key for e in extract_regex("BEN ACHOUR Mohamed Lamine | ARTT")}
    assert not any("hospital oued" in e.key for e in extract_regex("OUED SEBRINE Regional Hospital"))


def test_contact_directory_multi_hop_through_a_signature_block():
    tmp = Path(tempfile.mkdtemp())
    try:
        eng = default_engine(tmp)
        people = [("EL FASSI", "Nabil", "Directeur général", "n.elfassi"), ("BENNANI", "Rachid", "Directeur financier", "r.bennani"),
                  ("TAZI", "Leila", "Chef de projet", "l.tazi"), ("ALAMI", "Omar", "Juriste", "o.alami")] + \
                 [(f"NOM{c}", f"Prenom{c.lower()}", "Ingénieur", f"x.{c.lower()}") for c in "ABCDEFGHIJKLMNOP"]
        rows = "\n".join(f"| {s} {g} | Agence | {f} | {m}@agence.ma | +212 5 22 11 {i:02d} {i:02d} |"
                         for i, (s, g, f, m) in enumerate(people))
        docs = {
            "avis.md": "# Avis de résiliation du marché M-12\nLe marché M-12 de voirie conclu avec Atlas Voirie est "
                       "résilié aux torts du titulaire pour abandon de chantier.\nLa résiliation prend effet à la "
                       "date de notification du présent avis.\nFait à Ourika, le 3 mai 2026\n"
                       "Le Directeur général, Nabil EL FASSI",
            "annuaire.md": "# Annuaire de l'Agence\n| Nom | Organisme | Fonction | Courriel | Téléphone |\n"
                           "|---|---|---|---|---|\n" + rows,
            "budget.md": "# Budget\nLe budget de voirie 2026 s'élève à 12 000 000 dirhams.",
        }
        for name, text in docs.items():
            assert eng.ingest("t", "c", name, text.encode()).status == "indexed"
        r = eng.query("t", "c", "Quelle est l'adresse e-mail de la personne qui a signé l'avis de résiliation ?",
                      QueryOptions(top_k=5))
        assert any(b["label"].lower().endswith("fassi") for b in r["bridges"][:2]), r["bridges"]
        assert any("n.elfassi@agence.ma" in c["text"] for c in r["chunks"]), [c["doc_key"] for c in r["chunks"]]
        for c in list(eng._open.values()):
            c.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_arabic_normalisation_and_light_stemming():
    from rag2g.text import fold, index_forms, query_forms, tokens
    assert fold("أحمد") == fold("إحمد") == "احمد" and fold("مدرسة") == "مدرسه" and fold("مستشفى") == "مستشفي"
    assert fold("مُحَمَّد") == "محمد" and fold("١٢/١١/٢٠٢٦") == "12/11/2026" and fold("ﻟﻸﺷﻐﺎﻝ") == "للاشغال"
    assert tokens("رقم12 SARL") == ["رقم", "12", "SARL"]
    share = lambda a, b: set(index_forms(a)) & set(query_forms(b))            # noqa: E731
    assert share("والشبكات", "الشبكة") and share("وزارة", "الوزارة") and share("بتاريخ", "التاريخ")
    assert share("المغربية", "المغرب") and not share("شركة", "مدينة")


def test_latin_stems_follow_the_chunk_language_and_queries_try_both():
    from rag2g.text import detect_lang, latin_lang, stem_text
    assert latin_lang("The contractor delivered the pumps to the site of the client") == "en"
    assert latin_lang("Le titulaire a livré les pompes sur le site du client") == "fr"
    assert detect_lang("وقع السيد أحمد العلوي العقد مع شركة الأمل SARL") == "ar"
    en = stem_text("The contractor delivered the invoices", "en").split()
    q = fts_query("Which invoices were delivered?")
    assert "deliv" in en and '"deliv"' in q and '"invoic"' in q


def test_english_and_arabic_entities_share_keys_with_french_ones():
    keys = lambda t: {e.key for e in extract_regex(t)}                       # noqa: E731
    assert "amt:1250000.00" in keys("Total: $1,250,000.00") & keys("Montant : 1 250 000,00 DH") \
        & keys("المبلغ: ١٬٢٥٠٬٠٠٠٫٠٠ درهم")
    assert "date:2026-11-15" in keys("due on November 15, 2026") & keys("le 15 novembre 2026") \
        & keys("بتاريخ ١٥ نونبر ٢٠٢٦") & keys("on 2026-11-15")
    assert "date:2026-01-12" in keys("في 12 كانون الثاني 2026")
    assert "tel:551234567" in keys("Call +1 (555) 123-4567") & keys("Phone: (555) 123-4567")
    assert "name:احمد العلوي" in keys("وقع السيد أحمد العلوي، مدير الشركة")
    assert "name:الامل للاشغال" in keys("مع شركة الأمل للأشغال، ومقرها")
    assert "name:atlas engineering" in keys("Managing Director of Atlas Engineering Ltd")
    assert "id:45/2026" in keys("العقد رقم ٤٥/٢٠٢٦")


def test_answer_types_in_english_and_arabic():
    from rag2g.bridge import answer_types
    assert answer_types("What is the phone number of the manager of Atlas?") == {"telephone"}
    assert answer_types("Who signed the contract?") >= {"nom"} and answer_types("When was it paid?") == {"date"}
    assert answer_types("How much did the project cost?") == {"montant"}
    assert answer_types("ما هو رقم هاتف مدير شركة الأمل؟") == {"telephone"}
    assert answer_types("من وقع العقد؟") >= {"nom"} and answer_types("متى تم التسليم؟") == {"date"}
    assert answer_types("كم بلغت قيمة الصفقة؟") == {"montant"}


def test_person_names_link_across_scripts_and_name_orders():
    from rag2g.extract import translit_key
    keys = lambda t: {e.key for e in extract_regex(t)}                       # noqa: E731
    assert translit_key("Ahmed Bouziane") == translit_key("أحمد بوزيان") == "xlit:bzn hmd"
    assert translit_key("Idriss El Ouazzani") == translit_key("إدريس الوزاني")
    assert translit_key("Abdellah Youssef") == translit_key("عبد الله يوسف")
    assert translit_key("Karim Bennani") != translit_key("Salma Benjelloun")
    directory = keys("EL OUAZZANI Idriss | Directeur Général")
    assert {"name:idriss el ouazzani", "name:i el ouazzani"} <= directory
    assert translit_key("إدريس الوزاني") in directory & keys("signed by Mr. Idriss El Ouazzani, for the Employer")
    assert not any(k.startswith("name:") for k in keys("Quarterly Progress Report No. 2 by the Resident Engineer"))


def test_document_listing_questions_are_detected_in_three_languages():
    from rag2g.engine import _DOCSET
    for q in ["Quels documents mentionnent SNTR ?", "List every document that mentions Thomas Fairley.",
              "Which files refer to contract 014?", "ما هي جميع الوثائق التي يرد فيها اسم السيد أحمد بوزيان؟"]:
        assert _DOCSET.search(q), q
    assert not _DOCSET.search("Quel est le montant du marché ?")


def test_bilingual_rows_alias_translated_names_and_mixed_chunks_are_tagged():
    from rag2g.extract import extract_bilingual_aliases, name_ngram_keys
    from rag2g.text import chunk_lang
    pairs = extract_bilingual_aliases("Atlas Grands Travaux S.A. / شركة الأطلس للأشغال الكبرى\n"
                                      "BOUZIANE Ahmed | السيد أحمد بوزيان | Chef du Service des Marchés")
    assert ("name:atlas grands travaux", "name:الاطلس للاشغال الكبري") in pairs
    assert ("name:ahmed bouziane", "name:احمد بوزيان") in pairs
    assert "name:احمد بوزيان" in name_ngram_keys("ما هو رقم هاتف لأحمد بوزيان؟")
    assert chunk_lang("Attestation de référence — شهادة مرجعية للأشغال المنجزة بمدينة طنجة") == "mixed"
    assert chunk_lang("وقع المدير العام على الصفقة بتاريخ اليوم") == "ar"
    assert chunk_lang("The contractor shall deliver the pumps to the site of the employer.") == "en"


def test_multilingual_end_to_end_bare_names_alt_queries_and_overview():
    tmp = Path(tempfile.mkdtemp())
    try:
        eng = default_engine(tmp)
        docs = {
            "annuaire.md": "# Annuaire\nBOUZIANE Ahmed | السيد أحمد بوزيان | Chef du Service des Marchés | +212 6 61 07 33 84",
            "minutes.md": "# محضر الاجتماع\nحضر الاجتماع أحمد بوزيان ممثلا لمصلحة الصفقات وتمت مناقشة أجل التسليم.",
            "spec.md": "# Spécifications\nLe béton du réservoir est dosé à 400 kg de ciment par mètre cube.",
            "contract.md": "# Contract\nThe Contract Price is £4,870,250.00 exclusive of VAT. Payment within 56 days.",
        }
        for name, text in docs.items():
            assert eng.ingest("t", "c", name, text.encode()).status == "indexed"
        r = eng.query("t", "c", "ما هو هاتف أحمد بوزيان؟", QueryOptions(top_k=3))
        assert any(e["label"] for e in r["entities"]) and "+212 6 61 07 33 84" in r["context"]
        minutes = eng.collection("t", "c").entities_by_keys(["xlit:bzn hmd"])
        assert minutes and minutes[0][3] == 2              # the untitled Arabic mention is linked too
        assert eng.collection("t", "c").entities_by_keys(["name:احمد بوزيان"])[0][3] == 2
        r = eng.query("t", "c", "كم كمية الإسمنت في المتر المكعب من خرسانة الخزان؟",
                      QueryOptions(top_k=1, alt_queries=["dosage de ciment par mètre cube du béton du réservoir"]))
        assert "400 kg" in r["chunks"][0]["text"]
        ov = eng.overview("t", "c", topics=2)
        assert len(ov["topics"]) == 2 and sum(t["chunks"] for t in ov["topics"]) == ov["chunks"]
        r = eng.query("t", "c", "What are the main topics of these documents?")
        assert r["overview"] and r["context"].startswith("Collection overview")
        short = eng.query("t", "c", "What are the main topics of these documents?",
                          QueryOptions(max_context_chars=35))
        assert len(short["context"]) <= 35
        assert short["chunks"] == r["chunks"]
        scoped = eng.query("t", "c", "What are the main topics of these documents?",
                           QueryOptions(files=["contract.md"], max_context_chars=0))
        assert not scoped["context"] and "overview" not in scoped
        assert not scoped["bridges"] and not scoped["entities"]
        assert [c["doc_name"] for c in scoped["chunks"]] == ["contract.md"]
        for c in list(eng._open.values()):
            c.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)



def test_noisy_questions_typos_lowercase_codes_and_alias_doc_lists():
    tmp = Path(tempfile.mkdtemp())
    try:
        eng = default_engine(tmp)
        docs = {
            "marche.md": "# Marché\nLe marché EX-007 est attribué à Hydraulique du Nord Réseaux (HNR). "
                         "Le délai d'exécution est de 18 mois à compter de l'ordre de service.",
            "livraison.md": "# Livraison\nHNR a livré les pompes de la station le 12 mars 2026.",
            "budget.md": "# Budget\nLe budget annuel de fonctionnement s'élève à 2 400 000 dirhams.",
        }
        for name, text in docs.items():
            assert eng.ingest("t", "c", name, text.encode()).status == "indexed"
        col = eng.collection("t", "c")
        # a misspelt word gets the nearest index term, confirmed by the vector search
        from rag2g.engine import RagEngine
        fix = RagEngine._spelling(col, "quel est le délai d'exécutoin", [r[0] for r in col.search_vec(
            __import__("rag2g.embed", fromlist=["to_int8"]).to_int8(eng.embedder.embed_query("délai d'exécutoin"))[0], 20)])
        assert any(t.startswith("execu") for ts in fix.values() for t in ts), fix
        # a code typed in lowercase still matches the code entity
        r = eng.query("t", "c", "quel est le délai du marché ex-007 ?", QueryOptions(top_k=2))
        assert any(e["label"] == "EX-007" for e in r["entities"])
        # a document list follows aliases: "HNR" counts as Hydraulique du Nord Réseaux
        r = eng.query("t", "c", "Quels documents mentionnent Hydraulique du Nord Réseaux ?", QueryOptions(top_k=10))
        assert {"marche.md", "livraison.md"} <= {c["doc_key"] for c in r["chunks"]}, [c["doc_key"] for c in r["chunks"]]
        for c in list(eng._open.values()):
            c.close()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_translated_organisation_names_share_a_concept_key():
    from rag2g.concepts import concept_key
    from rag2g.extract import extract_regex
    k = concept_key("Blue Valley Water Company")
    assert k and k == concept_key("Compagnie des Eaux de la Vallée Bleue") == concept_key("شركة مياه الوادي الأزرق")
    assert concept_key("Oasis Development Fund") == concept_key("صندوق الواحة للتنمية")
    assert concept_key("Thomas Fairley") is None                     # proper nouns only: not an organisation
    # person names never get one, even when a given name is also a word (سلمى, عمر)
    keys = {e.key for e in extract_regex("حضرت السيدة سلمى القادري والسيد عمر بلحاج")}
    assert not any(k.startswith("concept:") for k in keys), keys
    keys = {e.key for e in extract_regex("Le contrat est signé avec Blue Rose Water Technologies.")}
    assert "concept:blue rose technology water" in keys, keys

def test_scanned_pages_and_images_use_ocr_when_available():
    """A page with only a picture of text: OCR'd if tesseract is installed, else reported."""
    import pymupdf
    from rag2g import ocr
    from rag2g.parsing import ParseReport, parse

    src = pymupdf.open()
    pg = src.new_page(width=595, height=842)
    pg.insert_text((60, 120), "Facture FA-2291 du 14 mars 2025", fontsize=22)
    pg.insert_text((60, 170), "Montant total : 18 400 MAD", fontsize=22)
    png = pg.get_pixmap(dpi=200).tobytes("png")
    scan = pymupdf.open()
    scan.new_page(width=595, height=842).insert_image(pymupdf.Rect(0, 0, 595, 842), stream=png)
    for name, data in (("scan.pdf", scan.tobytes()), ("photo.png", png)):
        rep = ParseReport()
        text = " ".join(b.text for b in parse(name, data, rep))
        if ocr.available():
            assert rep.pages_ocr == 1 and rep.pages_without_text == 0, (name, rep)
            assert "FA-2291" in text and "18 400" in text, text
        else:
            assert rep.pages_ocr == 0 and rep.pages_without_text == 1 and not text.strip(), (name, rep)


def test_olmocr_output_is_read_with_pages_and_builtin_ocr_can_be_skipped():
    import json as _json
    import pymupdf
    from rag2g.parsing import ParseReport, parse
    text = "Bordereau d'envoi\n\nCaution provisoire n° 7-7635.Montant : 18 400 MAD"
    rec = {"id": "x", "source": "olmocr", "text": text,
           "attributes": {"pdf_page_numbers": [[0, 19, 1], [19, len(text), 2]]}}
    for name, data in (("scan.json", _json.dumps(rec)), ("scan.jsonl", _json.dumps(rec) + "\n")):
        rep = ParseReport()
        blocks = list(parse(name, data.encode(), rep))
        assert any("7-7635" in b.text and b.page == 2 for b in blocks), [(b.text, b.page) for b in blocks]
        assert not any("pdf_page_numbers" in b.text for b in blocks)
    # ocr=False: a scanned page is left for the caller's OCR (olmOCR first), never read by Tesseract
    pg = pymupdf.open().new_page()
    pg.insert_text((60, 120), "Facture FA-2291", fontsize=22)
    scan = pymupdf.open()
    scan.new_page().insert_image(pymupdf.Rect(0, 0, 595, 842), stream=pg.get_pixmap(dpi=150).tobytes("png"))
    rep = ParseReport(allow_ocr=False)
    assert not "".join(b.text for b in parse("scan.pdf", scan.tobytes(), rep)).strip()
    assert rep.pages_ocr == 0 and rep.pages_without_text == 1


def test_pdf_hyphens_stored_as_soft_hyphens_are_kept_inside_lines():
    from rag2g.parsing import _SOFT_IN_LINE, _clean
    # what PyMuPDF returns for PDFs whose font maps "-" to U+00AD (Arial, many Word exports)
    raw = "Job number:\u00a0200701684\u00ad0836 on\u00addevice\nrecom\u00ad\nmendation"
    assert _clean(_SOFT_IN_LINE.sub("-", raw)) == "Job number: 200701684-0836 on-device\nrecommendation"
    if Path("C:/Windows/Fonts/arial.ttf").exists():      # end to end, through a real Arial PDF
        import pymupdf
        story = pymupdf.Story("<p>Experience with on-device ML. Job 200701684-0836</p>",
                              user_css="@font-face{font-family:A;src:url(arial.ttf)} p{font-family:A}",
                              archive=pymupdf.Archive("C:/Windows/Fonts"))
        buf = __import__("io").BytesIO()
        w = pymupdf.DocumentWriter(buf)
        dev = w.begin_page(pymupdf.paper_rect("a4"))
        story.place(pymupdf.paper_rect("a4") + (50, 50, -50, -50))
        story.draw(dev)
        w.end_page()
        w.close()
        text = " ".join(b.text for b in parse("x.pdf", buf.getvalue()))
        assert "on-device" in text and "200701684-0836" in text, text


def test_mcp_server_protocol_tools_and_file_filter():
    from rag2g import mcp_server
    tmp = Path(tempfile.mkdtemp())
    try:
        srv = mcp_server.Server("default", None)
        srv._eng = default_engine(tmp)
        try:
            r = srv.handle({"jsonrpc": "2.0", "id": 1, "method": "initialize",
                            "params": {"protocolVersion": "2025-06-18", "capabilities": {}}})
            assert r["result"]["protocolVersion"] == "2025-06-18" and r["result"]["capabilities"]["tools"]
            assert srv.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
            names = {t["name"] for t in srv.handle({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})["result"]["tools"]}
            assert {"search", "read_document", "add_files", "list_collections"} <= names

            def call(name, args):
                return srv.handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                                   "params": {"name": name, "arguments": args}})["result"]
            assert call("search", {"query": "x"})["isError"]            # no collection yet: a tool error
            d = tmp / "docs"
            d.mkdir()
            (d / "cv_ana.md").write_text("# Ana Lima\nContact: ana@example.com, +1 555 0101\n\n## Skills\n"
                                         "Built a Kubernetes operator in Go.\n", encoding="utf-8")
            (d / "offer_platform.md").write_text("# Platform Engineer offer\nWe need Kubernetes operators "
                                                 "written in Go. Kubernetes Kubernetes.\n", encoding="utf-8")
            added = call("add_files", {"paths": [str(d)], "collection": "hr"})
            assert not added["isError"] and "2 files" in added["content"][0]["text"], added
            res = call("search", {"query": "Kubernetes operator in Go", "files": ["cv_*"]})
            docs = {p["doc_name"] for p in res["structuredContent"]["passages"]}
            assert docs == {"cv_ana.md"}, docs                          # the filter keeps only CVs
            cid = res["structuredContent"]["passages"][0]["chunk_id"]
            around = call("read_document", {"chunk_id": cid, "before": 5, "after": 5})["content"][0]["text"]
            assert "ana@example.com" in around
            assert srv.handle({"jsonrpc": "2.0", "id": 4, "method": "nope"})["error"]["code"] == -32601
        finally:
            sys.stdout = srv.out                                        # Server redirects stdout to stderr
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def test_web_ui_keeps_the_file_and_renders_the_cited_page_highlighted():
    import io
    import pymupdf
    from fastapi import HTTPException
    from starlette.datastructures import UploadFile
    from rag2g import api
    tmp = Path(tempfile.mkdtemp())
    try:
        api._engine = default_engine(tmp)
        assert b"rag2g" in api.ui().body
        pdf = pymupdf.open()
        pdf.new_page().insert_text((60, 100), "Convention de prêt BNE-CP-2025-0417", fontsize=14)
        pdf.new_page().insert_text((60, 100), "Article 2 - Montant\nLe montant du prêt est fixé à 3 200 000 DAL.",
                                   fontsize=12)
        up = UploadFile(io.BytesIO(pdf.tobytes()), filename="convention.pdf")
        res = api.upload_document("web", up, doc_key=None, metadata=None, force=False, ocr=False, t="default")
        assert res["status"] == "indexed", res
        f = api.document_file("web", "convention.pdf", t="default")
        assert Path(f.path).read_bytes()[:5] == b"%PDF-" and f.media_type == "application/pdf"
        r = api.engine().query("default", "web", "Quel est le montant du prêt ?")
        top = r["chunks"][0]
        assert "2" in top["pages"] and "3 200 000" in top["text"], top
        png = api.document_page("web", "convention.pdf", 2, hl=top["text"], zoom=1.0, t="default")
        assert png.body[:4] == b"\x89PNG" and png.headers["X-Page-Count"] == "2"
        assert int(png.headers["X-Highlights"]) >= 1, png.headers
        for bad in (lambda: api.document_page("web", "convention.pdf", 3, t="default"),
                    lambda: api.tenant(".."), lambda: api.tenant("a/b")):
            try:
                bad()
                raise AssertionError("expected an HTTP error")
            except HTTPException as ex:
                assert ex.status_code in (404, 422)
        api.delete_document("web", "convention.pdf", t="default")
        assert not Path(f.path).exists()
    finally:
        api._engine = None
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    fns = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for f in fns:
        f()
        print("ok", f.__name__)
    print(f"{len(fns)} passed")
