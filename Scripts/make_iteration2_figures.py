#!/usr/bin/env python3
"""Iteration 2 figures: application architecture and link-prediction results.   python Scripts/make_iteration2_figures.py"""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
V = ROOT / "Visualization"
TXT, SUB = "#191919", "#666666"

# ---- 1. architecture -----------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(12, 5.6)); ax.set_xlim(0, 12); ax.set_ylim(0, 5.6); ax.axis("off")
def box(x, y, w, h, title, body, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", fc=fc, ec="#9aa5b1", lw=1))
    ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="top", fontsize=10.5, weight="bold", color=TXT)
    ax.text(x + w / 2, y + h - 0.55, body, ha="center", va="top", fontsize=8.3, color=SUB, linespacing=1.35)
def arrow(x1, y1, x2, y2):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color="#55606b", lw=1.3))
box(0.1, 3.3, 1.9, 1.9, "User question", "Streamlit web app\nor command line\n(App/streamlit_app.py,\nApp/cli.py)", "#eef4fc")
box(2.4, 3.3, 2.5, 1.9, "1. Linking", "entity aliases (exact,\nthen fuzzy match)\nconcept words ->\nrule-derived classes", "#eef4fc")
box(5.3, 3.3, 3.0, 1.9, "2. KG retrieval / reasoning", "multi-hop expansion\n(trek->village->district,\npeak<-trek, place<-trek)\nSPARQL aggregates\nTF-IDF fallback", "#eef4fc")
box(8.7, 3.3, 3.2, 1.9, "3. Retrieved context", "numbered facts F1..Fn tagged\nEXPLICIT / INFERRED (rule named)\n/ COMPUTED / PREDICTED\n+ reasoning paths", "#eef4fc")
box(8.7, 0.3, 3.2, 2.2, "4. LLM (same model for A/B)", "grounding prompt\n(App/prompts.py):\ncite fact ids, label predictions,\nsay INSUFFICIENT EVIDENCE\nwhen facts are missing", "#fdf1ea")
box(4.6, 0.3, 3.7, 2.2, "5. Grounded answer + evidence", "answer text (generated)\ncited facts split into explicit /\ninferred / computed / predicted\ncitation check: ids must exist", "#eaf7f3")
box(0.1, 0.3, 4.1, 2.2, "Knowledge graph (rdflib)", "ontology + A-Box (947 triples)\nOWL 2 RL closure (owlrl) + rules R1-R4\nprovenance: stored vs derived\nTransE predicted links (Results/)", "#f4f4f4")
arrow(2.0, 4.25, 2.4, 4.25); arrow(4.9, 4.25, 5.3, 4.25); arrow(8.3, 4.25, 8.7, 4.25)
arrow(10.3, 3.3, 10.3, 2.5); arrow(8.7, 1.4, 8.3, 1.4)
arrow(2.15, 2.5, 6.0, 3.3)
ax.text(3.2, 2.85, "graph queried at question time", fontsize=8, color=SUB, rotation=12)
ax.text(1.05, 2.95, "no facts found ->\nINSUFFICIENT EVIDENCE,\nLLM not called", fontsize=7.8, color="#b54708", ha="center")
fig.tight_layout(); fig.savefig(V / "it2_architecture.png", dpi=170); plt.close(fig)

# ---- 2. link prediction results (passesNearPeak) ----------------------------------------------
rows = list(csv.DictReader(open(ROOT / "Results" / "link_prediction_metrics.csv", encoding="utf8")))
rows = [r for r in rows if r["relation"] == "tg:passesNearPeak"]
names = {"TransE": "TransE", "rule_same_range": "Rule: same range", "popularity": "Popularity", "random": "Random"}
meth = [names[r["method"]] for r in rows]
mrr = [float(r["MRR"].split()[0]) for r in rows]; h10 = [float(r["Hits@10"].split()[0]) for r in rows]
mrr_sd = [float(r["MRR"].split()[-1]) for r in rows]; h10_sd = [float(r["Hits@10"].split()[-1]) for r in rows]
fig, ax = plt.subplots(figsize=(8, 3.8))
import numpy as np
x = np.arange(len(meth)); w = 0.36
b1 = ax.bar(x - w / 2 - 0.01, mrr, w, yerr=mrr_sd, color="#257de0", label="MRR", capsize=3, error_kw=dict(ecolor="#888", lw=1))
b2 = ax.bar(x + w / 2 + 0.01, h10, w, yerr=h10_sd, color="#f47230", label="Hits@10", capsize=3, error_kw=dict(ecolor="#888", lw=1))
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, 0.02, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=8.5, color="white", weight="bold")
ax.set_xticks(x, meth, color=TXT); ax.set_ylim(0, 1.1); ax.set_ylabel("score (higher is better)", color=SUB)
ax.spines[["top", "right"]].set_visible(False); ax.grid(axis="y", color="#e6e6e6"); ax.set_axisbelow(True)
ax.legend(frameon=False, loc="upper right")
ax.set_title("Recovering hidden trek -> peak links (passesNearPeak), mean ± sd over 5 splits", fontsize=10.5, color=TXT)
fig.tight_layout(); fig.savefig(V / "it2_link_prediction.png", dpi=170); plt.close(fig)
print("figures written")
