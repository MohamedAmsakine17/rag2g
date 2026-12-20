"""Score every results/<system>.json the same way and write results/RESULTS.md.

A question is a hit when one of its expected strings appears (accents, case and spaces
ignored) in one of the top-5 passages, and that passage comes from a gold document.
usage: python bench/compare/score.py <questions.json> <results_dir>
"""
import json
import re
import sys
import unicodedata
from pathlib import Path

ARABIC = re.compile(r"[\u064B-\u0652\u0640]")


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "")
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = ARABIC.sub("", s).casefold()
    for a, b in (("أ", "ا"), ("إ", "ا"), ("آ", "ا"), ("ى", "ي"), ("ة", "ه"), ("\u00ad", "")):
        s = s.replace(a, b)
    return re.sub(r"\s+", "", s)


def score(q: dict, hits: list[dict]) -> tuple[int, float]:
    exp = [norm(e) for e in q["expect"]]
    for i, h in enumerate(hits, 1):
        if q.get("docs") and h["doc_key"] not in q["docs"]:
            continue
        if any(e and e in norm(h["text"]) for e in exp):
            return 1, 1.0 / i
    return 0, 0.0


def main():
    qs = {q["id"]: q for q in json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))}
    rdir = Path(sys.argv[2])
    rows, cats, langs = [], sorted({q["cat"] for q in qs.values()}), sorted({q["lang"] for q in qs.values()})
    misses = {}
    for f in sorted(rdir.glob("*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        per = []
        for item in r["queries"]:
            h, rr = score(qs[item["id"]], item["hits"])
            per.append((qs[item["id"]], h, rr, item["ms"]))
        n = len(per)
        lat = sorted(x[3] for x in per)
        plen = [len(h["text"]) for item in r["queries"] for h in item["hits"]]
        row = {"system": r["system"], "setup": r["setup"],
               "hit5": sum(x[1] for x in per) / n, "mrr": sum(x[2] for x in per) / n,
               "cat": {c: (sum(x[1] for x in per if x[0]["cat"] == c), sum(1 for x in per if x[0]["cat"] == c)) for c in cats},
               "lang": {lg: (sum(x[1] for x in per if x[0]["lang"] == lg), sum(1 for x in per if x[0]["lang"] == lg)) for lg in langs},
               "p50": lat[n // 2], "p95": lat[min(n - 1, int(n * 0.95))],
               "index_s": r["index_s"], "load_s": r["load_s"],
               "peak_wset": r.get("peak_wset_mb"), "peak_commit": r.get("peak_commit_mb"),
               "avg_passage": round(sum(plen) / max(1, len(plen)))}
        rows.append(row)
        misses[r["system"]] = [x[0]["id"] for x in per if not x[1]]
    L = ["| System | hit@5 | MRR | " + " | ".join(cats) + " | " + " | ".join(f"q:{lg}" for lg in langs)
         + " | peak RAM (working set) | peak commit | model+load | index | query p50 / p95 | avg passage |",
         "|" + "---|" * (8 + len(cats) + len(langs))]
    for r in rows:
        L.append(f"| {r['system']} | **{r['hit5']:.2f}** | {r['mrr']:.2f} | "
                 + " | ".join(f"{a}/{b}" for a, b in r["cat"].values()) + " | "
                 + " | ".join(f"{a}/{b}" for a, b in r["lang"].values())
                 + f" | **{r['peak_wset']} MB** | {r['peak_commit']} MB | {r['load_s']} s | {r['index_s']} s | "
                 f"{r['p50']:.0f} / {r['p95']:.0f} ms | {r['avg_passage']} chars |")
    L.append("")
    L += [f"- **{r['system']}**: {r['setup']}" for r in rows]
    out = "\n".join(L)
    (rdir / "RESULTS.md").write_text(out + "\n", encoding="utf-8")
    (rdir / "misses.json").write_text(json.dumps(misses, indent=1), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
