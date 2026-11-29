#!/usr/bin/env python3
"""Step 2: load ontology + data, run OWL 2 RL reasoning (owlrl) and the SPARQL rule layer, execute every query,
and export results and inferred facts.   Usage: python run_pipeline.py   (needs rdflib, owlrl)
"""
import csv, io
from pathlib import Path
from rdflib import Graph, RDF, URIRef, Namespace, BNode
import owlrl

ROOT = Path(__file__).resolve().parent.parent
TG = Namespace("http://trailguard.pk/ontology#")
TGD = Namespace("http://trailguard.pk/resource/")

g = Graph()
g.parse(ROOT / "Ontology" / "trailguard_ontology.ttl")
tbox = len(g)
g.parse(ROOT / "RDF_Knowledge_Graph" / "trailguard_data.ttl")
asserted = Graph()
for t in g: asserted.add(t)
print(f"asserted triples: {len(asserted)} (ontology {tbox} + data {len(asserted)-tbox})")

def close(graph):
    owlrl.DeductiveClosure(owlrl.OWLRL_Semantics, axiomatic_triples=False, datatype_axioms=False).expand(graph)

close(g)                                   # OWL 2 RL: transitive, inverse, chain, equivalentClass, subClassOf, ...
g.update((ROOT / "SPARQL_Queries" / "rules.ru").read_text())   # rule layer R1-R4
close(g)                                   # re-close so R1-R4 results propagate (e.g. ExtremeAltitudeRisk -> HighAltitudeRisk)

# ---- inferred facts (only domain-relevant ones) ---------------------------
def keep(s, p, o):
    if not isinstance(s, URIRef) or isinstance(o, BNode) or str(s).startswith("http://www.w3.org"): return False
    if str(s).startswith(str(TG)) : return False                   # skip schema-level entailments
    if p == RDF.type and str(o).startswith("http://www.w3.org"): return False
    if p in (TG.visitsVillage,) : return True
    return str(p).startswith(str(TG)) or p == RDF.type
inferred = [(s, p, o) for (s, p, o) in g if (s, p, o) not in asserted and keep(s, p, o)]
inferred.sort(key=lambda t: (str(t[0]), str(t[1]), str(t[2])))
def short(x):
    x = str(x)
    return x.replace(str(TGD), "tgd:").replace(str(TG), "tg:").replace(str(RDF), "rdf:")
with open(ROOT / "Results" / "inferred_facts.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["subject", "predicate", "object"])
    for s, p, o in inferred: w.writerow([short(s), short(p), short(o)])
print(f"inferred domain facts: {len(inferred)}")

# ---- run queries -------------------------------------------------------
summary = []
for q in sorted((ROOT / "SPARQL_Queries").glob("q*.rq")):
    res = g.query(q.read_text())
    cols = [str(v) for v in res.vars]
    rows = [[("" if v is None else str(v.toPython() if hasattr(v, "toPython") else v)) for v in r] for r in res]
    out = ROOT / "Results" / (q.stem + "_results.csv")
    with open(out, "w", newline="") as f:
        w = csv.writer(f); w.writerow(cols); w.writerows(rows)
    summary.append((q.stem, len(rows)))
    print(f"{q.stem}: {len(rows)} rows")

# ---- proof that inferred facts are NOT stored: same queries on the asserted-only graph -----
proof = [["query", "rows_on_asserted_graph_only", "rows_after_reasoning"]]
for name in ("q09_inference_high_altitude", "q10_inference_permit", "q11_planner_8days_july", "q12_hunza_class"):
    qtext = (ROOT / "SPARQL_Queries" / f"{name}.rq").read_text()
    proof.append([name, len(list(asserted.query(qtext))), len(list(g.query(qtext)))])
with open(ROOT / "Results" / "inference_proof.csv", "w", newline="") as f: csv.writer(f).writerows(proof)
print(proof)

# export the closed graph (asserted + inferred) for loading demos
g2 = Graph(); g2.bind("tg", TG); g2.bind("tgd", TGD)
for s, p, o in asserted: g2.add((s, p, o))
for s, p, o in inferred: g2.add((s, p, o))
g2.serialize(ROOT / "RDF_Knowledge_Graph" / "trailguard_with_inferences.ttl", format="turtle")
print("wrote trailguard_with_inferences.ttl", len(g2), "triples")
