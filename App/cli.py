"""Command-line version of the TrailGuard-PK app.

  python App/cli.py "Which treks in Hunza need a permit?"
  python App/cli.py "..." --compare          also ask the LLM without the KG
  python App/cli.py "..." --retrieval-only   show the retrieved context without calling the LLM (no API key needed)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qa import answer_grounded, answer_llm_only, evidence_table  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--retrieval-only", action="store_true")
    a = ap.parse_args()
    res = answer_grounded(a.question, call_llm=not a.retrieval_only)
    print("QUESTION:", a.question)
    print("LINKED:", ", ".join(f"{b} ({c})" for _, b, c in res["linked"]) or "none",
          "| CONCEPTS:", ", ".join(res["concepts"]) or "none", "| RETRIEVERS:", ", ".join(res["method"]) or "none")
    print("\nREASONING PATHS:"); [print("  " + p) for p in res["paths"]] or print("  none")
    if a.retrieval_only:
        print("\nRETRIEVED CONTEXT:\n" + res["prompt_user"])
        return
    print(f"\nANSWER ({res['status']}, model {res['model']}):\n{res['answer']}")
    g = evidence_table(res)
    for k in ("EXPLICIT", "INFERRED", "COMPUTED", "PREDICTED"):
        if g[k]:
            print(f"\n{k} evidence cited:")
            for f in g[k]:
                print(f"  {f['id']}: {f['text']}   [{f['why']}]")
    if a.compare:
        print("\nLLM ONLY (no knowledge graph):\n" + answer_llm_only(a.question)["answer"])


if __name__ == "__main__":
    main()
