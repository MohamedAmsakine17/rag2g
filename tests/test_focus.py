import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from rag2g.chunking import chunk_blocks
from rag2g.focus import probes, refine, table_cell, version_weights
from rag2g.engine import QueryOptions, RagEngine
from rag2g.parsing import Block, parse


class FocusTests(unittest.TestCase):
    def test_workbook_with_notes_and_multiple_batches(self):
        import openpyxl
        book = openpyxl.Workbook()
        sheet = book.active
        sheet.append(["Sales report"])
        sheet.append(["Figures in thousands"])
        sheet.append(["Product", 2024, 2025])
        for i in range(205):
            sheet.append([f"Item {i}", 12, 15])
        stream = io.BytesIO()
        book.save(stream)
        book.close()
        chunks = list(chunk_blocks(parse("sales.xlsx", stream.getvalue()), "sales"))
        self.assertIn("Product | 2024 | 2025", chunks[-1].text)
        self.assertIn("Item 204 | 12 | 15", chunks[-1].text)

    def test_arabic_lookup_respects_file_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            eng = RagEngine(Path(tmp), None)
            try:
                for name, value in [("indoor.txt", 20), ("outside.txt", 30)]:
                    eng.ingest("tenant", "sensors", name, f"Temperature ambiante {value} C".encode())
                opts = QueryOptions(mode="lexical_graph", adaptive=True, files=["indoor.txt"])
                result = eng.query("tenant", "sensors", "ما درجة الحرارة؟", opts)
                self.assertEqual([c["doc_key"] for c in result["chunks"]], ["indoor.txt"])
            finally:
                eng.close()

    def test_fiscal_header_survives_splits(self):
        block = Block("table", "", header=["Millions", "", "Forecast"],
                      rows=[["Region", "2023-24", "2024-25"]] +
                           [[f"District {i}", "38", "42"] for i in range(180)])
        chunks = list(chunk_blocks([block], "Annual"))
        self.assertGreater(len(chunks), 2)
        for c in chunks:
            self.assertIn("Region | 2023-24 | 2024-25", c.text)
            self.assertIn("Millions", c.text)
        self.assertEqual(table_cell("district 179 in 2024-25", chunks[-1].text)["value"], "42")

    def test_ambiguous_year_or_row(self):
        body = "Site | 2023 | 2024\nNorth | 12 | 13"
        self.assertIsNone(table_cell("north 2023 and 2024", body))
        self.assertIsNone(table_cell("north 2024", body + "\nNorth | 80 | 81"))
        self.assertIsNone(table_cell("north 2024", body + " | 90"))
        self.assertEqual(table_cell("north 2024", body)["value"], "13")

    def test_versions_numeric_and_dates(self):
        names = {1: "pump_v2.9.pdf", 2: "pump_v2.10.pdf", 3: "valve_v4.pdf"}
        self.assertGreater(version_weights(names, "latest pump")[2], 1)
        self.assertLess(version_weights(names, "pump v2.9")[2], 1)
        self.assertNotIn(3, version_weights(names, "latest pump"))
        self.assertEqual(version_weights(names, "compare v2.9 and v2.10"), {})
        names = {1: "prices_2025-05-01.csv", 2: "prices_2025-10-01.csv"}
        self.assertGreater(version_weights(names, "prices 2025-05-01")[1], 1)
        self.assertEqual(version_weights({1: "AX450_v2.pdf", 2: "AX650_v3.pdf"}, "latest"), {})

    def test_probes_are_independent(self):
        queries = probes("Compare power for AX450 and AX650")
        self.assertTrue(any("ax450" in p and "ax650" not in p for p in queries))
        self.assertTrue(any("ax650" in p and "ax450" not in p for p in queries))
        self.assertLessEqual(len(queries), 4)
        self.assertIn("temperature", probes("ما درجة الحرارة؟")[0])

    def test_other_products_do_not_take_comparison_slots(self):
        rows = {i: SimpleNamespace(doc_name=name, doc_key=name, text="power")
                for i, name in enumerate(["AX450.pdf", "AX450_notes.pdf", "AX650.pdf"])}
        scores = {0: 1., 1: .7, 2: .4}
        refine("Compare power for AX450 and AX650", list(rows), rows, scores, {}, lambda: None)
        self.assertGreater(scores[2], scores[1])
