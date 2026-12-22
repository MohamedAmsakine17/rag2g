"""Offline checks for lexical operation, update cost and service boundaries."""
import asyncio
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag2g.engine import QueryOptions, RagEngine, ResourceLimits
import numpy as np


class Encoder:
    dim = 8
    name = "fixture"
    fingerprint = "r1"

    def __init__(self):
        self.seen = []

    def embed_documents(self, texts):
        self.seen.extend(texts)
        return np.ones((len(texts), self.dim), dtype=np.float32)

    def embed_query(self, text):
        return np.ones(self.dim, dtype=np.float32)


class EdgeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def engine(self, encoder=None, **limits):
        eng = RagEngine(self.root, encoder, limits=ResourceLimits(**limits))
        self.addCleanup(eng.close)
        return eng

    def test_memory_restart_scope_revision_and_expiry(self):
        from rag2g.memory import RevisionConflict
        eng = self.engine()
        mem = eng.collection("tenant", "docs").memory
        first = mem.remember("robot", "north dock", "operator", key="home", expected_revision=0)
        episode = mem.remember("robot", "وصل الروبوت", "sensor")
        eng.close()
        eng = self.engine()
        mem = eng.collection("tenant", "docs").memory
        self.assertEqual(mem.recall("robot", "الروبوت")[0]["key"], episode["key"])
        self.assertEqual(mem.recall("robot", "north")[0]["revision"], first["revision"])
        self.assertFalse(mem.recall("other"))
        self.assertFalse(eng.collection("other", "docs").memory.recall("robot"))
        self.assertFalse(eng.collection("tenant", "elsewhere").memory.recall("robot"))
        self.assertFalse(eng.query("tenant", "docs", "north")["chunks"])
        with self.assertRaises(RevisionConflict):
            mem.remember("robot", "new", "operator", "home", expected_revision=0)
        with self.assertRaises(RevisionConflict):
            mem.remember("robot", "new", "operator", episode["key"])
        with patch("rag2g.memory.time.time", return_value=100):
            mem.remember("robot", "south dock", "operator", "home", 2, first["revision"])
            self.assertEqual(len(mem.recall("robot", key="home", history=True)), 2)
            self.assertFalse(mem.recall("robot", "north"))
            self.assertTrue(mem.recall("robot", "south"))
        self.assertFalse(mem.recall("robot", key="home"))
        self.assertEqual(mem.forget("robot", "home"), 2)
        self.assertFalse(mem.recall("robot", key="home", history=True))
        self.assertEqual(mem.forget("robot", episode["key"]), 1)
        self.assertFalse(mem.recall("robot", "الروبوت"))

    def test_arabic_layout_and_retry_fallback(self):
        from rag2g import ocr
        def tsv(text):
            return "\n".join(f"5\t1\t1\t1\t1\t1\t{x}\t0\t{w}\t15\t94\t{t}"
                             for x, w, t in [(300, 80, text), (150, 100, "000,00"),
                                             (90, 50, "370"), (60, 20, "2")])
        self.assertEqual(ocr._layout_text(tsv("درهم")), "درهم 2 370 000,00")
        self.assertEqual(ocr._layout_text(tsv("USD")), "USD 000,00 370 2")
        self.assertEqual(ocr._arabic_line([(20, 100, "000.00"), (130, 10, "5")]), "000.00 5")
        first = "الضمان المؤقت " * 5
        with patch.object(ocr, "_binary", return_value="test"), patch.object(ocr, "_langs", return_value="ara"), \
                patch.dict(os.environ, RAG_OCR_ARABIC_RETRY="1"), patch.object(
                    ocr.subprocess, "run", side_effect=[subprocess.CompletedProcess([], 0, first.encode()),
                                                        subprocess.TimeoutExpired("test", 1)]) as run:
            self.assertEqual(ocr.ocr_png(b"image"), first)
            self.assertEqual(run.call_count, 2)

    def test_contact_affiliation_and_chained_evidence(self):
        from rag2g.verification import verify
        from rag2g.store import ChunkRow
        directory = ChunkRow(1, "d", "directory.txt", 0, "", "Mira Shah | mira@example.org", "table", 1, 1)
        source = ChunkRow(2, "s", "notes.txt", 0, "", "Mira Shah chaired the annual design committee.", "text", 1, 1)
        for name in ("Acme", "acme"):
            ids, _ = verify(f"What is Mira Shah's email at {name}?", [1], {1: directory}, lambda: None)
            self.assertFalse(ids)
        links = {1: [(source, "Mira Shah", {"annual", "committee"})]}
        question = "What is the email of the chair of the annual design committee?"
        ids, meta = verify(question, [1], {1: directory}, lambda: None, links=links)
        self.assertEqual(ids, [1])
        self.assertEqual(meta["sources"][1]["chunk_id"], source.id)
        directory.text = "Mira Shah | unavailable\nAlex Day | alex@example.org"
        ids, _ = verify(question, [1], {1: directory}, lambda: None, links=links)
        self.assertFalse(ids)

    def test_window_page_and_identifier_boundaries(self):
        from rag2g.store import ChunkRow
        from rag2g.adaptive import passage_windows
        from unittest.mock import Mock
        col = Mock()
        data = [ChunkRow(i, doc, "manual.pdf", i, "", text, "text", page, page, 4)
                for i, doc, page, text in [(1, "a", 1, "Climate controls"), (2, "a", 1, "Adjust slowly"),
                                           (3, "a", 2, "Other page"), (4, "b", 1, "Other document")]]
        col.doc_chunks.return_value = data
        rows = {2: data[1]}
        self.assertFalse(passage_windows(col, [2], rows, "What voltage for AX-42?", lambda: None, True))
        self.assertEqual(passage_windows(col, [2], rows, "Climate controls", lambda: None, False), {2: [1, 2]})
        self.assertEqual(rows[2].text, "Climate controls\nAdjust slowly")

    def test_disambiguate_year_and_ocr_container(self):
        from rag2g import ocr
        eng = self.engine()
        for year in (2024, 2025):
            eng.ingest("t", "docs", f"manual_{year}.txt", b"Transit system inspection protocol")
        for question, year in (("current inspection protocol", 2025), ("inspection protocol 2024", 2024)):
            r = eng.query("t", "docs", question, QueryOptions(adaptive=True, mode="bm25"))
            self.assertEqual(r["chunks"][0]["doc_name"], f"manual_{year}.txt")
        with patch.dict(os.environ, RAG_OCR_IMAGE="rag2g:arabic-best"):
            command = ocr._command("docker")
            self.assertIn("--network=none", command)
            self.assertIn("--pull=never", command)
        self.assertEqual(ocr._arabic_line([(130, 100, ")800.00"), (80, 40, "760"), (50, 20, "6")]),
                         "(6 760 800.00")

    def test_reference_estimates_require_matching_profile(self):
        from rag2g._reference_rates import FINGERPRINT
        from rag2g.calibration import estimate
        signals = dict(bm25=1, dense=1)
        self.assertIsNone(estimate(signals, "graph", True, "other"))
        self.assertIsNone(estimate(signals, "bm25", True, FINGERPRINT))
        r = estimate(signals, "graph", True, FINGERPRINT)
        self.assertEqual(r["votes"], 2)
        self.assertTrue(0 < r["probability"] < 1)

    def test_verified_abstention_suppresses_unchecked_output(self):
        e = self.engine(Encoder())
        e.ingest("a", "docs", "pump.txt", b"Pump AX-420 service takes 60 minutes.")
        e.ingest("a", "docs", "other.txt", b"Pump AX-42 service takes 20 minutes.")
        for mode in ("bm25", "dense", "hybrid", "graph"):
            opts = QueryOptions(mode=mode, verify=True, adaptive=True, files=["pump.txt"])
            result = e.query("a", "docs", "How long does pump AX-42 service take?", opts)
            self.assertEqual(result["verification"]["decision"], "abstain")
            for key in ("chunks", "context", "bridges", "entities"):
                self.assertFalse(result[key])
            self.assertNotIn("overview", result)
        opts = QueryOptions(mode="bm25", verify=True)
        q = "How long does pump AX-42 service take?"
        r = e.query("a", "docs", q, opts)
        self.assertEqual(r["verification"]["decision"], "supported")
        self.assertEqual(r["verification"]["matched_ids"], ["ax-42"])
        self.assertIn("20 minutes", r["context"])
        self.assertNotIn("60 minutes", r["context"])
        self.assertEqual(r["chunks"][0]["rank"], 1)
        self.assertNotIn("verification", e.query("a", "docs", q))
        e.ingest("a", "docs", "revision.txt", b"Pump AX-42 service takes 45 minutes.")
        conflict = e.query("a", "docs", q, opts)
        self.assertEqual(conflict["verification"]["reason"], "conflicting_values")
        self.assertFalse(conflict["context"])
        e.collection("a", "docs").delete_document("revision.txt")
        self.assertIn("20 minutes", e.query("a", "docs", q, opts)["context"])

    def test_verified_fields_and_numbered_items(self):
        e = self.engine()
        opts = QueryOptions(mode="bm25", verify=True)
        def check(query):
            return e.query("a", "docs", query, opts)
        e.ingest("a", "docs", "guide.txt", "Section 3 : module AX-100. Rendement 96 watts.".encode())
        self.assertFalse(check("Quel module dans la deuxième section ?")["chunks"])
        self.assertFalse(check("What percentage for module AX-100?")["context"])
        e.ingest("a", "docs", "page.txt", "Section 2 : module AX-200. Rendement 95%.".encode())
        self.assertIn("AX-200", check("Quel module dans la deuxième section ?")["context"])
        self.assertIn("95%", check("ما نسبة كفاءة AX-200؟")["context"])
        e.ingest("a", "docs", "staff.txt", b"Priya Raman has 8 years of experience.")
        self.assertFalse(check("How many years of experience does Ari Zorvella have?")["chunks"])
        self.assertFalse(check("What is Priya Raman's email?")["chunks"])
        self.assertFalse(check("What is the address of ZZQ4444?")["chunks"])
        self.assertEqual(check("x" * 1100 + " module")["verification"]["decision"], "abstain")
        opts.max_context_chars = 8
        self.assertEqual(check("module AX-200")["context"], "")

    def test_checked_device_values(self):
        e = self.engine()
        opts = QueryOptions(mode="bm25", verify=True)
        def ask():
            return e.query("a", "devices", "What voltage for sensor AX-12?", opts)
        for text in ("Sensor AX-12 is offline. Sensor AX-13 uses 24 V.",
                     "Sensor AX-12 has a temperature of 24 °C.",
                     "Sensor AX-12 uses 12 V or 24 V."):
            e.ingest("a", "devices", "sensors.txt", text.encode())
            result = ask()
            self.assertEqual(result["verification"]["decision"], "abstain")
            self.assertEqual(result["context"], "")
        e.ingest("a", "devices", "sensors.txt", b"Sensor AX-12 uses 24 V.")
        self.assertIn("24 V", ask()["context"])

    def test_verified_empty_and_mcp(self):
        from rag2g.mcp_server import Server
        e = self.engine()
        e.collection("a", "docs")
        opts = QueryOptions(mode="bm25", verify=True)
        self.assertEqual(e.query("a", "docs", "x", opts)["verification"]["reason"], "no_candidates")
        e.ingest("a", "docs", "x.txt", b"Gateway XR-24 is offline")
        with patch.object(sys, "stdout"):
            server = Server("a", "docs")
            server._eng = e
            msg, data = server.t_search({"query": "Gateway XR-26", "verify": True})
            self.assertIn("abstain", msg)
            self.assertFalse(data["passages"])
            self.assertEqual(data["verification"]["confidence"], "low")

    def test_adaptive_scope_limit_and_updates(self):
        from rag2g.adaptive import rerank
        e = self.engine(max_rerank_chunks=2)
        for name, body in [("RZ-42 - spec.txt", "Pump RZ-42 service takes 15 minutes."),
                           ("RZ-42 - guide.txt", "Pump service manual."),
                           ("KM-13 - spec.txt", "Pump KM-13 service takes 40 minutes.")]:
            e.ingest("a", "docs", name, body.encode())
        q = "How long does pump RZ-42 service take?"
        opts = QueryOptions(mode="bm25", adaptive=True, files=["RZ-42*"])
        with patch("rag2g.adaptive.rerank", wraps=rerank) as spy:
            result = e.query("a", "docs", q, opts)
            ids = spy.call_args.args[1]
            self.assertLessEqual(len(ids), 2)
            self.assertTrue(all(spy.call_args.args[2][i].doc_key.startswith("RZ-42") for i in ids))
        self.assertNotIn("40 minutes", result["context"])
        self.assertIn("15 minutes", result["chunks"][0]["text"])
        self.assertTrue(result["chunks"][0]["evidence"]["answer_type"])
        self.assertTrue(result["chunks"][0]["evidence"]["exact_id"])
        e.ingest("a", "docs", "RZ-42 - spec.txt", b"Pump RZ-42 service takes 30 minutes.")
        updated = e.query("a", "docs", q, opts)
        self.assertIn("30 minutes", updated["context"])
        self.assertNotIn("15 minutes", updated["context"])
        original = e.query("a", "docs", q, QueryOptions(mode="bm25"))
        self.assertFalse(any("evidence" in c for c in original["chunks"]))
        with self.assertRaises(ValueError):
            ResourceLimits(max_rerank_chunks=0)

    def test_adaptive_dense_unchanged_and_no_second_embedding(self):
        e = self.engine(Encoder())
        e.ingest("a", "docs", "manual.txt", b"Cooling takes 12 minutes.")
        for mode in ("dense", "hybrid"):
            with patch.object(e.embedder, "embed_query", wraps=e.embedder.embed_query) as embed:
                r = e.query("a", "docs", "How long does cooling take?", QueryOptions(mode=mode, adaptive=True))
                embed.assert_called_once()
                self.assertEqual("evidence" in r["chunks"][0], mode == "hybrid")

    def test_answer_boost_is_bounded_and_respects_filters(self):
        engine = self.engine(Encoder())
        for file, text in [("a.txt", "Gateway service contact details"),
                           ("b.txt", "Gateway service help@example.com"),
                           ("c.txt", "Gateway service takes 15 minutes")]:
            self.assertEqual(engine.ingest("a", "docs", file, text.encode()).status, "indexed")

        def scores(question, boost=0, **kwargs):
            opts = QueryOptions(mode="hybrid", answer_boost=boost, **kwargs)
            result = engine.query("a", "docs", question, opts)
            return {c["doc_key"]: c["score"] for c in result["chunks"]}

        for question, key in [("What email reaches gateway service?", "b.txt"),
                              ("How long does gateway service take?", "c.txt"),
                              ("Quel est le délai du service gateway ?", "c.txt"),
                              ("ما هي المهلة لخدمة gateway؟", "c.txt")]:
            base = scores(question)
            boosted = scores(question, 1)
            self.assertGreater(base[key], 0)
            self.assertAlmostEqual(boosted[key], base[key] * 2, places=4)
            self.assertEqual(base["a.txt"], boosted["a.txt"])
            self.assertEqual(list(scores(question, 1, files=["a.txt"])), ["a.txt"])
        self.assertEqual(scores("gateway service"), scores("gateway service", 1))
        for value in (-1, 1.1, float("nan")):
            with self.assertRaises(ValueError):
                scores("gateway", value)

    def test_lexical_cold_start(self):
        script = """
import sys
from rag2g.engine import QueryOptions, default_engine
e = default_engine(sys.argv[1])
assert e.ingest('a','docs','spec.txt',b'Gateway port 8080').status == 'indexed'
r = e.query('a','docs','Gateway port', QueryOptions(mode='bm25', adaptive=True, verify=True))
assert r['mode']=='bm25' and '8080' in r['context']
assert not {'numpy','sqlite_vec','onnxruntime','tokenizers','scipy','spacy'}.intersection(sys.modules)
e.close()
"""
        subprocess.run([sys.executable, "-B", "-c", script, str(self.root)], check=True,
                       cwd=Path(__file__).resolve().parents[1],
                       env=dict(os.environ, RAG_LEXICAL_ONLY="1", RAG_MODELS_DIR=str(self.root / "missing")))
        e = self.engine()
        col = e.collection("a", "docs")
        self.assertFalse(col.db.execute("SELECT 1 FROM sqlite_master WHERE name='chunks_vec'").fetchone())
        with self.assertRaises(ValueError):
            e.query("a", "docs", "gateway", QueryOptions(mode="dense"))
        with self.assertRaises(ValueError):
            self.engine(Encoder()).collection("a", "docs")
        self.assertTrue(col.delete_document("spec.txt"))
        self.assertEqual(e.query("a", "docs", "gateway")["chunks"], [])

    def test_vector_index_is_read_only_without_encoder(self):
        e = self.engine(Encoder())
        e.ingest("a", "v", "doc.txt", b"compare prices")
        self.assertEqual(e.collection("a", "v").stats()["entities"], 0)
        self.assertIn("prices", e.query("a", "v", "prices")["context"])
        e.close()
        lexical = self.engine()
        self.assertIn("prices", lexical.query("a", "v", "prices")["context"])
        with self.assertRaises(ValueError):
            lexical.ingest("a", "v", "doc.txt", b"wrong replacement")
        with self.assertRaises(ValueError):
            lexical.collection("a", "v").delete_document("doc.txt")
        with self.assertRaises(ValueError):
            lexical.drop_collection("a", "v")

    def test_selective_embedding_and_revision_lifetime(self):
        model = Encoder()
        e = self.engine(model)
        before = b"# Alpha\nFirst section.\n# Beta\nSecond section."
        after = before.replace(b"Second", b"Third")
        self.assertEqual(e.ingest("t", "d", "file.md", before).embedded_chunks, 2)
        self.assertEqual(e.ingest("t", "d", "file.md", before).status, "unchanged")
        e.close()
        e = self.engine(model)
        changed = e.ingest("t", "d", "file.md", after)
        self.assertEqual((changed.embedded_chunks, changed.reused_chunks), (1, 1))
        self.assertEqual(len(model.seen), 3)
        self.assertIn("Third", model.seen[-1])
        col = e.collection("t", "d")
        self.assertEqual(e.ingest("t", "d", "file.md", after, meta={"source": 2}).embedded_chunks, 0)
        self.assertEqual(col.documents()[0]["meta"]["source"], 2)
        self.assertEqual(e.ingest("t", "d", "file.md", after, doc_key="copy").reused_chunks, 2)
        self.assertEqual(e.ingest("t", "d", "file.md", after, force=True).embedded_chunks, 2)
        self.assertEqual(e.ingest("other", "d", "file.md", after).embedded_chunks, 2)
        self.assertTrue(col.delete_document("copy"))
        self.assertTrue(col.delete_document("file.md"))
        self.assertEqual(col.db.execute("SELECT COUNT(*) FROM embedding_keys").fetchone()[0], 0)
        self.assertEqual(e.ingest("t", "d", "file.md", after).embedded_chunks, 2)
        e.close()
        model.fingerprint = "r2"
        with self.assertRaises(ValueError):
            self.engine(model).collection("t", "d")

    def test_duplicate_chunks_across_batches_and_rollback(self):
        e = self.engine(Encoder())
        repeated = b"# Identical\nRepeat this line.\n" * 70
        original = e.ingest("a", "b", "doc.md", repeated)
        self.assertEqual((original.embedded_chunks, original.reused_chunks), (1, 69))
        col = e.collection("a", "b")
        version = col.data_version()
        with patch.object(col, "_bump_version", side_effect=OSError("simulated full disk")):
            failed = e.ingest("a", "b", "doc.md", b"# Changed\nNew content.")
            self.assertEqual(failed.status, "error")
        self.assertEqual(col.data_version(), version)
        self.assertEqual(col.db.execute("SELECT COUNT(*) FROM embedding_keys").fetchone()[0], 70)
        self.assertEqual(e.ingest("a", "b", "doc.md", repeated).status, "unchanged")
        changed = e.ingest("a", "b", "doc.md", b"# Changed\nNew content.")
        self.assertEqual(changed.embedded_chunks, 1)

    def test_resource_limits(self):
        e = self.engine(Encoder(), max_archive_members=1, max_chunks_per_file=1, max_file_mb=1,
                        max_candidates=2, max_context_chars=12, max_graph_nodes=1)
        with self.assertRaises(ValueError):
            e.ingest("a", "c", "doc.txt", b"x" * (2**20 + 1))
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr("one.txt", "one")
            z.writestr("two.txt", "two")
        self.assertIn("budget", e.ingest("a", "c", "a.zip", archive.getvalue()).error)
        self.assertEqual(e.ingest("a", "c", "a.md", b"original EX-401").status, "indexed")
        self.assertIn("budget", e.ingest("a", "c", "a.md", b"# One\nalpha\n# Two\nbeta").error)
        with self.assertRaises(ValueError):
            e.query("a", "c", "original", QueryOptions(top_k=3))
        with self.assertRaisesRegex(ValueError, "graph node budget"):
            e.query("a", "c", "original", QueryOptions(top_k=1))
        opts = QueryOptions(mode="hybrid", top_k=1, files=["a.md"])
        r = e.query("a", "c", "original", opts)
        self.assertEqual(r["chunks"][0]["text"], "original EX-401")
        self.assertLessEqual(len(r["context"]), 12)
        e.limits = ResourceLimits(query_timeout_ms=1)
        with patch("rag2g.engine.time.monotonic", side_effect=[0, 1]):
            with self.assertRaises(TimeoutError):
                e.query("a", "c", "original")

    def test_http_grants(self):
        from rag2g import api

        reader, writer = "r" * 24, "w" * 24
        with patch.object(api, "_TOKEN", ""):
            grants = api._tenant_tokens(json.dumps({"blue": {"read": reader, "write": writer}}))
            for invalid in ("{}", "null", '{"a":{"read":""}}', json.dumps({"a":{"read":reader},"A":{"write":writer}})):
                with self.assertRaises(ValueError):
                    api._tenant_tokens(invalid)
        eng = self.engine()
        eng.ingest("blue", "docs", "one.txt", b"blue gateway")
        eng.ingest("red", "docs", "one.txt", b"red gateway")

        async def request(method, path, token=reader, tenant="blue", body=None, params=b""):
            events = []
            async def receive():
                return {"type": "http.request", "body": body or b'{"collection":"docs","query":"gateway"}'}
            async def send(message):
                events.append(message)
            await api.app({"type": "http", "method": method, "path": path, "query_string": params,
                           "headers": [(b"authorization", ("Bearer " + token).encode()),
                                       (b"x-tenant-id", tenant.encode()), (b"content-type", b"application/json")]},
                          receive, send)
            return events[0]["status"], events[-1]["body"]

        with patch.object(api, "_GRANTS", grants), patch.object(api, "_engine", eng):
            status, data = asyncio.run(request("POST", "/v1/query"))
            self.assertEqual(status, 200)
            self.assertIn(b"blue gateway", data)
            self.assertNotIn(b"red gateway", data)
            path = "/v1/collections/docs/memory"
            body = b'{"agent":"r","value":"west","source":"user","key":"dock","expected_revision":0}'
            self.assertEqual(asyncio.run(request("POST", path, body=body))[0], 403)
            self.assertEqual(asyncio.run(request("POST", path, writer, body=body))[0], 200)
            self.assertEqual(asyncio.run(request("POST", path, writer, body=body))[0], 409)
            self.assertIn(b"west", asyncio.run(request("GET", path, params=b"agent=r"))[1])
            self.assertEqual(asyncio.run(request("DELETE", path, writer, params=b"agent=r&key=dock"))[0], 200)
            self.assertEqual(asyncio.run(request("POST", "/v1/query", tenant="red"))[0], 403)
            self.assertEqual(asyncio.run(request("GET", "/v1/collections", token="invalid"))[0], 401)
            self.assertEqual(asyncio.run(request("DELETE", "/v1/collections/docs"))[0], 403)
            self.assertEqual(asyncio.run(request("POST", "/v1/collections/docs/documents"))[0], 403)
            self.assertEqual(asyncio.run(request("GET", "/v1/collections/docs/documents/one.txt/file",
                                               tenant="red"))[0], 403)
            with patch.object(api._requests, "acquire", return_value=False):
                self.assertEqual(asyncio.run(request("POST", "/v1/query"))[0], 503)
            self.assertEqual(asyncio.run(request("DELETE", "/v1/collections/docs", writer))[0], 200)
            self.assertEqual(eng.list_collections("red"), ["docs"])

    def test_mcp_root_and_read_only(self):
        from rag2g.mcp_server import Server, ToolError

        allowed = self.root / "allowed"
        allowed.mkdir()
        (allowed / "doc.txt").write_text("gateway port 8080")
        outside = self.root / "outside.txt"
        outside.write_text("unrelated")
        with patch.object(sys, "stdout"), patch.dict(os.environ, RAG_MCP_ROOT=str(allowed), RAG_MCP_READ_ONLY="0"):
            server = Server("blue", "docs")
            server._eng = self.engine()
            with self.assertRaises(ToolError):
                server.t_add_files({"paths": [str(outside)]})
            server.t_add_files({"paths": [str(allowed)]})
            self.assertIn("8080", server.t_search({"query": "gateway"})[0])
            server.t_remember(dict(agent="r", source="user", value="docked"))
            self.assertIn("docked", server.t_recall(dict(agent="r"))[0])
            os.environ["RAG_MCP_READ_ONLY"] = "1"
            with self.assertRaises(ToolError):
                server.t_remember(dict(agent="r", source="user", value="docked"))
            with self.assertRaises(ToolError):
                server.t_add_files({"paths": [str(allowed)]})
            tools = server.handle({"id": 1, "method": "tools/list"})["result"]["tools"]
            self.assertNotIn("add_files", [t["name"] for t in tools])

    def test_cli_lexical_roundtrip(self):
        source = self.root / "input.txt"
        source.write_text("gateway port 8080")
        env = dict(os.environ, RAG_DATA_DIR=str(self.root / "index"), RAG_MODELS_DIR=str(self.root / "absent"))
        for cmd, args in [("ingest", ["--lexical-only", str(source)]), ("stats", []),
                          ("query", ["--mode", "bm25", "--json", "gateway"])]:
            result = subprocess.check_output([sys.executable, "-B", "-m", "rag2g", cmd, "--collection", "edge", *args],
                                             cwd=Path(__file__).resolve().parents[1], env=env)
        self.assertIn("8080", json.loads(result)["context"])
        self.assertFalse((self.root / "absent").exists())


if __name__ == "__main__":
    unittest.main()
