"""Audit ambiguous matches and rescore unchanged rankings with extra source context."""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from score import score
from shared_suite import SYSTEMS, validate

# Source cues chosen from repeated figures in the shared export.
CUES = {
    "P103": "9.2.1 LM2596 Fixed Output Series",
    "P104": "optional output ripple filter",
    "P107": "Electrical Characteristics",
    "P108": "V = 18 V",
    "P121": "Your 2023 taxable income",
    "P122": "Your 2023 taxable income",
    "P125": "rental real estate",
    "P126": "Your 2024 taxable income",
    "P127": "Your 2024 taxable income",
    "P130": "qualified REIT dividends",
    "P144": "Responsable de compte",
    "P158": "Refonte des processus de comptabilisation",
}


def signature(part):
    return tuple(part["docs"]), tuple(part["expect"]), part["locator"]


def main(work, systems=SYSTEMS, result_dir=None):
    questions = HERE / "questions.json"
    qs = json.loads(questions.read_text(encoding="utf8"))
    cues = {signature(q): CUES[q["id"]] for q in qs if q["id"] in CUES}
    folder, results = work / "index", result_dir or work / "results"
    with (folder / "shared.jsonl").open(encoding="utf8") as f:
        all_hits = [{"doc_key": r["file"].split("_")[0], "text": r["text"]}
                    for r in map(json.loads, f)]
    for q in qs:
        for part in q.get("evidence", [q]):
            if signature(part) in cues:
                part.setdefault("requires", []).append(cues[signature(part)])
        if not score(q, all_hits)[0]:
            raise ValueError("Missing source match for " + q["id"])
    print("All questions have matching indexed evidence.")
    validate(folder, results, systems, questions)
    rows = []
    for system in systems:
        items = json.loads((results / (system + ".json")).read_text(encoding="utf8"))["queries"]
        ranks = [(q["id"], score(q, item["hits"])[1]) for q, item in zip(qs, items)]
        paired = {q["id"] for q in qs if q.get("evidence")}
        first = sum(rr == 1 for _, rr in ranks)
        single = sum(rr > 0 and key not in paired for key, rr in ranks)
        both = sum(rr > 0 and key in paired for key, rr in ranks)
        rows.append((single + both, first, system, single, both))
    print("| System | First / 60 | Single / 60 | Both / 8 | Total / 68 |")
    print("|---|---:|---:|---:|---:|")
    for total, first, name, single, both in sorted(rows, reverse=True):
        print(f"| {name} | {first} | {single} | {both} | {total} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--systems", nargs="+", choices=SYSTEMS, default=SYSTEMS)
    parser.add_argument("--results", type=Path)
    args = parser.parse_args()
    main(args.work, args.systems, args.results)
