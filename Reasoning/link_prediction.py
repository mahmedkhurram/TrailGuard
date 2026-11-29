#!/usr/bin/env python3
"""Iteration 2, modern KG reasoning - Option A: link prediction / KG completion with TransE.

What it does
  1. Builds the training graph from the ASSERTED entity-to-entity triples of the A-Box (no literals, no inferred facts).
  2. Hides 20% of two relations, tg:passesNearPeak (trek -> peak) and tg:inRange (feature -> mountain range).
     These hidden triples are the test set.
  3. Trains TransE (Bordes et al., 2013) on the rest: every entity and relation is a vector, and a true triple
     (h, r, t) should satisfy h + r ~ t, so the score is -||h + r - t||.
  4. For every hidden triple, ranks all candidate tails of the right type (all peaks, or all ranges) and reports
     MRR, Hits@1/3/10 and mean rank in the filtered setting, against three baselines.
  5. Retrains on the full graph and writes NEW predicted links (Results/predicted_links.csv). These are
     predictions, not facts: the app shows them with the label PREDICTED.

Usage:  python link_prediction.py            (needs numpy, rdflib)
"""
import csv, json, random
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from rdflib import Graph, Namespace, RDF, RDFS, URIRef

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "Results"
TG = Namespace("http://trailguard.pk/ontology#")
TGD = Namespace("http://trailguard.pk/resource/")

CFG = dict(dim=50, margin=1.0, lr=0.01, epochs=400, negatives=5, test_fraction=0.2, seeds=[0, 1, 2, 3, 4])
TARGETS = [TG.passesNearPeak, TG.inRange]
SKIP = {TG.sourceKeys, TG.fieldsToVerify, RDFS.label}


def short(u):
    return str(u).replace(str(TGD), "tgd:").replace(str(TG), "tg:").replace(str(RDF), "rdf:")


# ---------------------------------------------------------------- data
def load_triples():
    g = Graph()
    g.parse(ROOT / "RDF_Knowledge_Graph" / "trailguard_data.ttl")
    triples = []
    for s, p, o in g:
        if p in SKIP or not isinstance(o, URIRef):
            continue                                   # TransE needs entity -> entity edges; literals are left out
        triples.append((str(s), str(p), str(o)))
    labels = {str(s): str(o) for s, o in g.subject_objects(RDFS.label)}
    types = defaultdict(set)
    for s, o in g.subject_objects(RDF.type):
        types[str(o)].add(str(s))
    return sorted(set(triples)), labels, types


def split(triples, seed):
    """Hold out test_fraction of each target relation. A test triple is kept only if its head and tail
    still occur in training, otherwise the model has no vector for them."""
    rng = random.Random(seed)
    train, test = [], []
    for rel in map(str, TARGETS):
        rel_tr = [t for t in triples if t[1] == rel]
        rng.shuffle(rel_tr)
        test += rel_tr[: max(1, int(round(len(rel_tr) * CFG["test_fraction"])))]
    test_set = set(test)
    train = [t for t in triples if t not in test_set]
    seen = Counter([t[0] for t in train] + [t[2] for t in train])
    kept = [t for t in test if seen[t[0]] and seen[t[2]]]
    train += [t for t in test if t not in kept]          # unusable test triples go back into training
    return train, kept


# ---------------------------------------------------------------- TransE
class TransE:
    def __init__(self, ents, rels, dim, seed):
        self.e_id = {e: i for i, e in enumerate(ents)}
        self.r_id = {r: i for i, r in enumerate(rels)}
        rng = np.random.default_rng(seed)
        b = 6 / np.sqrt(dim)                               # uniform init from Bordes et al. (2013)
        self.E = rng.uniform(-b, b, (len(ents), dim))
        self.R = rng.uniform(-b, b, (len(rels), dim))
        self.R /= np.linalg.norm(self.R, axis=1, keepdims=True)
        self.rng = rng

    def dist(self, h, r, t):
        return np.linalg.norm(self.E[h] + self.R[r] - self.E[t], axis=-1)

    def fit(self, triples, epochs, lr, margin, negatives):
        X = np.array([[self.e_id[h], self.r_id[r], self.e_id[t]] for h, r, t in triples])
        n_e = len(self.e_id)
        for _ in range(epochs):
            self.E /= np.maximum(np.linalg.norm(self.E, axis=1, keepdims=True), 1e-9)   # entity vectors on unit sphere
            pos = np.repeat(X, negatives, axis=0)
            neg = pos.copy()
            corrupt_head = self.rng.random(len(neg)) < 0.5                            # replace head or tail at random
            rand = self.rng.integers(0, n_e, len(neg))
            neg[corrupt_head, 0] = rand[corrupt_head]
            neg[~corrupt_head, 2] = rand[~corrupt_head]
            dp = self.E[pos[:, 0]] + self.R[pos[:, 1]] - self.E[pos[:, 2]]
            dn = self.E[neg[:, 0]] + self.R[neg[:, 1]] - self.E[neg[:, 2]]
            np_, nn_ = np.linalg.norm(dp, axis=1), np.linalg.norm(dn, axis=1)
            active = (margin + np_ - nn_) > 0                                         # margin ranking loss is > 0
            if not active.any():
                continue
            gp = dp[active] / np.maximum(np_[active, None], 1e-9)                     # d||x||/dx = x/||x||
            gn = dn[active] / np.maximum(nn_[active, None], 1e-9)
            P, N = pos[active], neg[active]
            gE = np.zeros_like(self.E); gR = np.zeros_like(self.R)
            np.add.at(gE, P[:, 0], gp); np.add.at(gE, P[:, 2], -gp); np.add.at(gR, P[:, 1], gp)
            np.add.at(gE, N[:, 0], -gn); np.add.at(gE, N[:, 2], gn); np.add.at(gR, N[:, 1], -gn)
            self.E -= lr * gE
            self.R -= lr * gR
        return self

    def tail_scores(self, h, r, candidates):
        hi, ri = self.e_id[h], self.r_id[r]
        c = np.array([self.e_id[x] for x in candidates])
        return -np.linalg.norm(self.E[hi] + self.R[ri] - self.E[c], axis=1)          # higher = more plausible


# ---------------------------------------------------------------- evaluation
def candidates_for(rel, types):
    return sorted(types[str(TG.Peak)]) if rel == str(TG.passesNearPeak) else sorted(types[str(TG.MountainRange)])


def filtered_rank(scores, cands, true_t, known_true):
    """Filtered setting (Bordes et al., 2013): other true tails are removed before ranking."""
    s = {c: v for c, v in zip(cands, scores) if c == true_t or c not in known_true}
    order = sorted(s, key=lambda c: -s[c])
    return order.index(true_t) + 1, order


def metrics(ranks):
    r = np.array(ranks, dtype=float)
    return dict(MRR=float(np.mean(1 / r)), Hits1=float(np.mean(r <= 1)), Hits3=float(np.mean(r <= 3)),
                Hits10=float(np.mean(r <= 10)), MeanRank=float(np.mean(r)), n=len(r))


def baseline_scores(name, h, rel, cands, train, rng):
    if name == "random":
        return [rng.random() for _ in cands]
    tails = Counter(t for (_, r, t) in train if r == rel)
    if name == "popularity":                       # most frequent tail of this relation in training
        return [tails[c] for c in cands]
    if name == "rule_same_range":
        # symbolic heuristic: for trek->peak, prefer peaks in the range the trek traverses;
        # for feature->range, prefer the range of the treks that pass/top-out at the feature.
        out = defaultdict(set)
        for s, r, o in train:
            out[(s, r)].add(o)
        if rel == str(TG.passesNearPeak):
            trek_ranges = out[(h, str(TG.traversesRange))]
            peak_range = {s: o for s, r, o in train if r == str(TG.inRange)}
            return [(1000 if peak_range.get(c) in trek_ranges else 0) + tails[c] for c in cands]
        votes = Counter()
        for s, r, o in train:
            if o == h and r in (str(TG.passesNearPeak), str(TG.hasHighestPoint)):
                votes.update(out[(s, str(TG.traversesRange))])
        return [votes[c] for c in cands]
    raise ValueError(name)


def run():
    RES.mkdir(exist_ok=True)
    triples, labels, types = load_triples()
    ents = sorted({x for h, _, t in triples for x in (h, t)})
    rels = sorted({r for _, r, _ in triples})
    print(f"training graph: {len(triples)} entity-entity triples, {len(ents)} entities, {len(rels)} relations")
    lab = lambda u: labels.get(u, short(u))

    rows, detail = [], []
    for seed in CFG["seeds"]:
        train, test = split(triples, seed)
        known = defaultdict(set)
        for h, r, t in triples:
            known[(h, r)].add(t)
        model = TransE(ents, rels, CFG["dim"], seed).fit(train, CFG["epochs"], CFG["lr"], CFG["margin"], CFG["negatives"])
        rng = random.Random(seed)
        ranks = defaultdict(list)
        for h, r, t in test:
            cands = candidates_for(r, types)
            others = known[(h, r)] - {t}
            rk, order = filtered_rank(model.tail_scores(h, r, cands), cands, t, others)
            ranks[("TransE", r)].append(rk)
            if seed == CFG["seeds"][0]:
                detail.append([seed, lab(h), short(r), lab(t), rk, " | ".join(lab(c) for c in order[:5])])
            for b in ("random", "popularity", "rule_same_range"):
                rb, _ = filtered_rank(baseline_scores(b, h, r, cands, train, rng), cands, t, others)
                ranks[(b, r)].append(rb)
        for (method, r), rk in ranks.items():
            rows.append(dict(seed=seed, method=method, relation=short(r), **metrics(rk)))
        print(f"seed {seed}: train {len(train)}, test {len(test)}")

    # mean +- std over seeds
    summary = []
    for method in ("TransE", "rule_same_range", "popularity", "random"):
        for rel in map(short, TARGETS):
            sel = [x for x in rows if x["method"] == method and x["relation"] == rel]
            agg = {k: (np.mean([x[k] for x in sel]), np.std([x[k] for x in sel])) for k in ("MRR", "Hits1", "Hits3", "Hits10", "MeanRank")}
            summary.append([method, rel, sum(x["n"] for x in sel) // len(sel)] +
                           [f"{m:.3f} ± {s:.3f}" if k != "MeanRank" else f"{m:.1f} ± {s:.1f}" for k, (m, s) in agg.items()])
    with open(RES / "link_prediction_metrics.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["method", "relation", "test_triples", "MRR", "Hits@1", "Hits@3", "Hits@10", "MeanRank"]); w.writerows(summary)
    with open(RES / "link_prediction_test_ranks_seed0.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["seed", "head", "relation", "hidden_true_tail", "rank_of_true_tail", "top5_predicted_tails"]); w.writerows(detail)
    with open(RES / "link_prediction_per_seed.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    # ---- final model on ALL asserted triples -> new candidate links (PREDICTIONS, not facts) ----
    model = TransE(ents, rels, CFG["dim"], 0).fit(triples, CFG["epochs"], CFG["lr"], CFG["margin"], CFG["negatives"])
    known = defaultdict(set)
    for h, r, t in triples:
        known[(h, r)].add(t)
    pred = []
    for trek in sorted(types[str(TG.Trek)]):
        cands = [c for c in candidates_for(str(TG.passesNearPeak), types) if c not in known[(trek, str(TG.passesNearPeak))]]
        sc = model.tail_scores(trek, str(TG.passesNearPeak), cands)
        for c, s in sorted(zip(cands, sc), key=lambda x: -x[1])[:3]:
            pred.append([short(trek), lab(trek), "tg:passesNearPeak", short(c), lab(c), round(float(s), 4), "PREDICTED (TransE, not verified)"])
    with open(RES / "predicted_links.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["trek", "trek_label", "relation", "peak", "peak_label", "transe_score", "status"]); w.writerows(pred)
    (RES / "link_prediction_config.json").write_text(json.dumps(CFG, indent=2))

    print("\nmean ± std over", len(CFG["seeds"]), "random splits (filtered ranking)")
    print(f"{'method':16} {'relation':18} {'n':>3} {'MRR':>14} {'Hits@1':>14} {'Hits@3':>14} {'Hits@10':>14} {'MeanRank':>12}")
    for r in summary:
        print(f"{r[0]:16} {r[1]:18} {r[2]:>3} " + " ".join(f"{x:>14}" for x in r[3:7]) + f" {r[7]:>12}")
    print(f"\nwrote {len(pred)} predicted links -> Results/predicted_links.csv")


if __name__ == "__main__":
    run()
