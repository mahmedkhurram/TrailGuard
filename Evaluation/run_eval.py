#!/usr/bin/env python3
"""Iteration 2 evaluation: LLM only (A) vs LLM + knowledge graph (B) on 10 competency questions.

Both conditions use the same model, temperature and token limit (App/llm.py). Expected answers come from the
SPARQL gold queries of Iteration 1 (Results/qNN_*_results.csv), i.e. from the verified KG.

Scoring (automatic, then checked by hand; see Results/evaluation/eval_results.csv column manual_override):
  list questions  - entities of the expected type mentioned in the answer are matched against the expected set.
                    correct = every expected item mentioned (recall 1) and no wrong item (precision 1).
                    wrong items = unsupported / hallucinated claims.
  number questions - correct = the expected group and its numbers appear (altitude +-15 m, days +-0.6).
Evidence available: A has no graph evidence; B has evidence when it cites valid fact ids.

Also runs 3 insufficient-evidence questions and saves 3 explainability examples.

Usage:  python Evaluation/run_eval.py            (needs an LLM key in .env; about 26 LLM calls)
        python Evaluation/run_eval.py --only CQ03 CQ11
"""
import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "App"))
from kg import TG, load_kg                     # noqa: E402
from llm import settings                       # noqa: E402
from qa import answer_grounded, answer_llm_only, evidence_table  # noqa: E402
from retriever import aliases, norm, trek_aliases  # noqa: E402

OUT = Path(os.getenv("EVAL_OUT", ROOT / "Results" / "evaluation"))
SLEEP = float(os.getenv("EVAL_SLEEP", "4"))    # seconds between calls, for free-tier rate limits


def gold(qfile, col):
    with open(ROOT / "Results" / f"{qfile}_results.csv", newline="", encoding="utf8") as f:
        return [r[col] for r in csv.DictReader(f)]


def gold_rows(qfile):
    with open(ROOT / "Results" / f"{qfile}_results.csv", newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


CQS = [
    dict(id="CQ02", type="filtering", gold="q02_filter",
         q="Which restricted-zone treks stay below 4,500 m and last at most 12 days?",
         kind="list", universe=["Trek"], expect=lambda: gold("q02_filter", "trek")),
    dict(id="CQ03", type="multi-hop", gold="q03_multihop_hunza_peaks",
         q="Which treks start from a village in Hunza and pass a peak above 6,000 m?",
         kind="list", universe=["Trek", "Peak"],
         expect=lambda: sorted(set(gold("q03_multihop_hunza_peaks", "trek")) | set(gold("q03_multihop_hunza_peaks", "peak")))),
    dict(id="CQ04", type="multi-hop + property path", gold="q04_multihop_range_region",
         q="For treks starting in Khyber Pakhtunkhwa, which peaks do they pass and in which range do those peaks lie?",
         kind="list", universe=["Trek", "Peak", "MountainRange"],
         expect=lambda: sorted(set(gold("q04_multihop_range_region", "trek")) | set(gold("q04_multihop_range_region", "peak"))
                               | set(gold("q04_multihop_range_region", "range")))),
    dict(id="CQ07", type="aggregation", gold="q07_aggregation_range",
         q="Which mountain range has the most treks, and what is their average maximum altitude?",
         kind="numbers", expect=lambda: [gold_rows("q07_aggregation_range")[0]],
         fields=[("range", None), ("treks", 0), ("avgMaxAlt", 15)]),
    dict(id="CQ08", type="aggregation", gold="q08_aggregation_difficulty",
         q="What is the average maximum altitude and duration for each difficulty level?",
         kind="numbers", expect=lambda: gold_rows("q08_aggregation_difficulty"),
         fields=[("difficulty", None), ("avgMaxAlt", 15), ("avgDays", 0.6)]),
    dict(id="CQ09", type="inference (R1)", gold="q09_inference_high_altitude",
         q="Which treks are high-altitude risk treks and therefore require acclimatization days?",
         kind="list", universe=["Trek"], expect=lambda: gold("q09_inference_high_altitude", "trek")),
    dict(id="CQ10", type="multi-hop + inference (R3)", gold="q10_inference_permit",
         q="In which districts do permit-required treks start?",
         kind="list", universe=["District"], expect=lambda: gold("q10_inference_permit", "district")),
    dict(id="CQ11", type="inference (R4) + filtering", gold="q11_planner_8days_july",
         q="I have 8 days in July and no altitude experience: which treks suit me?",
         kind="list", universe=["Trek"], expect=lambda: gold("q11_planner_8days_july", "trek")),
    dict(id="CQ12", type="multi-hop + inference (property chain, defined class)", gold="q12_hunza_class",
         q="Which treks are Hunza treks?",
         kind="list", universe=["Trek"], expect=lambda: gold("q12_hunza_class", "trek")),
    dict(id="CQ13", type="multi-hop via inverse property", gold="q13_peaks_many_treks",
         q="Which peaks are near two or more treks?",
         kind="list", universe=["Peak"], expect=lambda: gold("q13_peaks_many_treks", "peak")),
]

INSUFFICIENT = ["What is the permit fee for the K2 Base Camp Trek?",
                "Which hotels can I stay at in Skardu?",
                "What is the capital of France?"]

EXPLAIN = ["Which treks start from a village in Hunza and pass a peak above 6,000 m?",
           "I have 8 days in July and no altitude experience: which treks suit me?",
           "Which other peaks might be visible on the Batura Glacier Trek?"]


# ------------------------------------------------------------------ matching
def mentions(text, kinds, kg):
    """Entities of the given classes mentioned in text (longest alias first, no overlaps)."""
    index, trek_al = [], trek_aliases(kg)
    for k in kinds:
        for n in kg.instances(TG[k]):
            for a in (trek_al[n] if k == "Trek" else aliases(kg.name(n), False)):
                if len(a) >= 2:
                    index.append((norm(a), kg.name(n)))
    index.sort(key=lambda x: -len(x[0]))
    t, taken, found = norm(text), [], set()
    for a, name in index:
        for m in re.finditer(re.escape(a), t):
            s0, e0 = m.start() + 1, m.end() - 1          # ignore the padding spaces shared by neighbours
            if any(s < e0 and s0 < e for s, e in taken):
                continue
            taken.append((s0, e0)); found.add(name)
    return found


def numbers(text):
    return [float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*\.?\d*", text)]


def score(cq, answer, kg):
    if not answer or answer.startswith("[LLM error]"):
        return dict(correct=False, detail="no answer", wrong=[], missing=[])
    if cq["kind"] == "list":
        exp = set(cq["expect"]())
        got = mentions(answer, cq["universe"], kg)
        missing, wrong = sorted(exp - got), sorted(got - exp)
        rec = (len(exp) - len(missing)) / len(exp)
        prec = (len(got & exp) / len(got)) if got else 0.0
        return dict(correct=not missing and not wrong, recall=round(rec, 2), precision=round(prec, 2),
                    missing=missing, wrong=wrong, detail=f"recall {rec:.2f}, precision {prec:.2f}")
    # numbers: every expected row must be mentioned with its numbers near the group name
    t, ok_rows, missing = answer, 0, []
    nums = numbers(t)
    for row in cq["expect"]():
        good = True
        for f, tol in cq["fields"]:
            if tol is None:
                good &= norm(row[f]) in norm(t)
            else:
                v = float(row[f]); good &= any(abs(n - v) <= tol for n in nums)
        ok_rows += good
        if not good:
            missing.append(row[cq["fields"][0][0]])
    n = len(cq["expect"]())
    return dict(correct=ok_rows == n, missing=missing, wrong=[], detail=f"{ok_rows}/{n} expected rows with correct numbers")


def expected_text(cq):
    if cq["kind"] == "list":
        return "; ".join(cq["expect"]())
    return "; ".join(", ".join(f"{k}={r[k]}" for k, _ in cq["fields"]) for r in cq["expect"]())


# ------------------------------------------------------------------ run
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    kg = load_kg()
    cfg = settings()
    print(f"model {cfg['model']} at {cfg['base_url']}, temperature {cfg['temperature']}, max_tokens {cfg['max_tokens']}")
    rows, raw = [], []
    for cq in CQS:
        if args.only and cq["id"] not in args.only:
            continue
        print(f"\n{cq['id']}: {cq['q']}")
        a = answer_llm_only(cq["q"]); time.sleep(SLEEP)
        b = answer_grounded(cq["q"]); time.sleep(SLEEP)
        sa, sb = score(cq, a["answer"], kg), score(cq, b["answer"], kg)
        ev_b = b["status"] == "grounded" and bool(b["cited"])
        rows.append({"cq": cq["id"], "type": cq["type"], "question": cq["q"], "expected": expected_text(cq),
                     "answer_A_llm_only": a["answer"], "answer_B_kg_grounded": b["answer"],
                     "correct_A": "Yes" if sa["correct"] else "No", "correct_B": "Yes" if sb["correct"] else "No",
                     "evidence_A": "No", "evidence_B": "Yes" if ev_b else "No",
                     "score_A": sa["detail"], "score_B": sb["detail"],
                     "wrong_items_A": "; ".join(sa["wrong"]), "wrong_items_B": "; ".join(sb["wrong"]),
                     "missing_items_A": "; ".join(sa["missing"]), "missing_items_B": "; ".join(sb["missing"]),
                     "status_B": b["status"], "cited_B": " ".join(b["cited"]), "facts_retrieved_B": len(b["facts"]) + len(b["aggregates"]),
                     "manual_override": ""})
        raw.append(dict(cq=cq["id"], A=a, B={k: v for k, v in b.items() if k not in ("facts", "aggregates")},
                        B_facts=[{k: str(v) for k, v in f.items() if k not in ("s", "p", "o")} for f in b["facts"] + b["aggregates"]]))
        print(f"  A: {rows[-1]['correct_A']} ({sa['detail']})   B: {rows[-1]['correct_B']} ({sb['detail']}, {b['status']})")

    if rows:
        with open(OUT / "eval_results.csv", "w", newline="", encoding="utf8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
        (OUT / "eval_raw.json").write_text(json.dumps(raw, indent=1, default=str), encoding="utf8")
        ca = sum(r["correct_A"] == "Yes" for r in rows); cb = sum(r["correct_B"] == "Yes" for r in rows)
        wa = sum(len([x for x in r["wrong_items_A"].split("; ") if x]) for r in rows)
        wb = sum(len([x for x in r["wrong_items_B"].split("; ") if x]) for r in rows)
        summary = dict(model=cfg["model"], base_url=cfg["base_url"], temperature=cfg["temperature"],
                       max_tokens=cfg["max_tokens"], questions=len(rows), correct_A=ca, correct_B=cb,
                       evidence_A=0, evidence_B=sum(r["evidence_B"] == "Yes" for r in rows),
                       wrong_items_A=wa, wrong_items_B=wb, run_at=time.strftime("%Y-%m-%d %H:%M:%S"))
        (OUT / "eval_summary.json").write_text(json.dumps(summary, indent=2))
        with open(OUT / "eval_table.md", "w", encoding="utf8") as f:
            f.write(f"Model: {cfg['model']}, temperature {cfg['temperature']} (same for A and B)\n\n")
            f.write("| CQ / question | Expected answer | LLM only (A) | KG-grounded (B) | Correct? A / B | Evidence available? A / B |\n|---|---|---|---|---|---|\n")
            for r in rows:
                c = lambda s: s.replace("\n", " ").replace("|", "/")
                f.write(f"| {r['cq']}: {c(r['question'])} | {c(r['expected'])} | {c(r['answer_A_llm_only'])} | {c(r['answer_B_kg_grounded'])} "
                        f"| {r['correct_A']} / {r['correct_B']} | {r['evidence_A']} / {r['evidence_B']} |\n")
            f.write(f"\nCorrect: A {ca}/{len(rows)}, B {cb}/{len(rows)}. Wrong (unsupported) items named: A {wa}, B {wb}.\n")
        print(f"\nCORRECT  A (LLM only): {ca}/{len(rows)}   B (KG-grounded): {cb}/{len(rows)}")
        print(f"wrong items named  A: {wa}   B: {wb}")

    if not args.only:
        ins = []
        for q in INSUFFICIENT:
            b = answer_grounded(q); time.sleep(SLEEP)
            ins.append(dict(question=q, status=b["status"], answer=b["answer"], linked=[x[1] for x in b["linked"]]))
            print(f"\n[insufficient-evidence test] {q}\n  -> {b['status']}: {b['answer'][:160]}")
        (OUT / "insufficient_evidence_tests.json").write_text(json.dumps(ins, indent=1), encoding="utf8")

        md = []
        for i, q in enumerate(EXPLAIN, 1):
            b = answer_grounded(q); time.sleep(SLEEP)
            g = evidence_table(b)
            md.append(f"## Example {i}: {q}\n\n**Linked:** {', '.join(x[1] for x in b['linked']) or 'none'}; "
                      f"**concepts:** {', '.join(b['concepts']) or 'none'}; **retrievers:** {', '.join(b['method'])}\n")
            md.append("**Reasoning paths:**\n" + "\n".join(f"- {p}" for p in b["paths"][:10]) + "\n")
            for k, title in (("EXPLICIT", "Explicit knowledge"), ("INFERRED", "Inferred knowledge"),
                             ("COMPUTED", "Computed (SPARQL)"), ("PREDICTED", "Predicted (not confirmed)")):
                if g[k]:
                    md.append(f"**{title} cited:**\n" + "\n".join(f"- {f['id']}: {f['text']} ({f['why']})" for f in g[k]) + "\n")
            md.append(f"**Generated text (LLM, {b['model']}), status {b['status']}:**\n\n> " + b["answer"].replace("\n", "\n> ") + "\n")
        (OUT / "explainability_examples.md").write_text("\n".join(md), encoding="utf8")
        print(f"\nwrote {OUT}/eval_results.csv, eval_table.md, eval_summary.json, insufficient_evidence_tests.json, explainability_examples.md")


if __name__ == "__main__":
    main()
