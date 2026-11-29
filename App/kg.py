"""Knowledge-graph layer of the TrailGuard-PK QA app.

Loads the ontology and the A-Box, runs the same reasoning as Iteration 1 (OWL 2 RL closure with owlrl, then the
SPARQL rule layer R1-R4) and keeps track of where every triple comes from:

  EXPLICIT   stored in RDF_Knowledge_Graph/trailguard_data.ttl
  INFERRED   derived by an OWL axiom or a rule (the axiom/rule is named)
  PREDICTED  a link proposed by the TransE link-prediction model (Results/predicted_links.csv); never treated as fact
"""
import csv
from functools import lru_cache
from pathlib import Path

import owlrl
from rdflib import Graph, Literal, Namespace, RDF, RDFS, URIRef

ROOT = Path(__file__).resolve().parent.parent
TG = Namespace("http://trailguard.pk/ontology#")
TGD = Namespace("http://trailguard.pk/resource/")

# predicates that are bookkeeping, not domain facts
HIDDEN = {TG.fieldsToVerify, TG.sourceKeys, TG.difficultyRank, RDFS.label}
# rdf:type objects too generic to be worth showing
GENERIC_TYPES = {TG.Place, TG.MountainFeature}
RULE_CLASSES = {TG.HighAltitudeRisk: "rule R1 (maxAltitude >= 3500 m)",
                TG.ExtremeAltitudeRisk: "rule R2 (maxAltitude >= 5500 m)",
                TG.PermitRequiredTrek: "rule R3 (trek in Restricted zone)",
                TG.BeginnerFriendlyTrek: "rule R4 (Easy/Moderate and not HighAltitudeRisk)"}
DEFINED_CLASSES = {TG.HunzaTrek, TG.GilgitBaltistanTrek, TG.ChitralTrek}
MONTHS = ["", "January", "February", "March", "April", "May", "June", "July", "August", "September",
          "October", "November", "December"]


def _close(g):
    owlrl.DeductiveClosure(owlrl.OWLRL_Semantics, axiomatic_triples=False, datatype_axioms=False).expand(g)


class KG:
    def __init__(self, with_predictions=True):
        self.tbox = Graph(); self.tbox.parse(ROOT / "Ontology" / "trailguard_ontology.ttl")
        self.abox = Graph(); self.abox.parse(ROOT / "RDF_Knowledge_Graph" / "trailguard_data.ttl")
        self.asserted = self.tbox + self.abox
        g = Graph()
        for t in self.asserted:
            g.add(t)
        _close(g)
        g.update((ROOT / "SPARQL_Queries" / "rules.ru").read_text())
        _close(g)
        self.g = g
        self.label = {}
        for s, o in g.subject_objects(RDFS.label):
            self.label.setdefault(s, str(o))
        self.sources = {}
        with open(ROOT / "Dataset" / "sources.csv", newline="", encoding="utf8") as f:
            for r in csv.DictReader(f):
                self.sources[r["key"]] = (r["description"], r["url"])
        self.predicted = []
        p = ROOT / "Results" / "predicted_links.csv"
        if with_predictions and p.exists():
            with open(p, newline="", encoding="utf8") as f:
                for r in csv.DictReader(f):
                    self.predicted.append((URIRef(r["trek"].replace("tgd:", str(TGD))), TG.passesNearPeak,
                                           URIRef(r["peak"].replace("tgd:", str(TGD))), float(r["transe_score"])))

    # ------------------------------------------------------------------ naming
    def name(self, x):
        if isinstance(x, Literal):
            return str(x.toPython())
        if x in self.label:
            return self.label[x]
        s = str(x)
        return s.split("#")[-1].split("/")[-1]

    def prop_name(self, p):
        if p == RDF.type:
            return "is a"
        return self.label.get(p, self.name(p))

    # ------------------------------------------------------------------ provenance
    def is_explicit(self, t):
        return t in self.abox

    def why_inferred(self, s, p, o):
        """Name the schema axiom or rule that produces an inferred triple."""
        if p == RDF.type and o in RULE_CLASSES:
            return RULE_CLASSES[o]
        if p == TG.requiresAcclimatization:
            return RULE_CLASSES[TG.HighAltitudeRisk]
        if p == TG.requiresPermit:
            return RULE_CLASSES[TG.PermitRequiredTrek]
        if p == RDF.type and o in DEFINED_CLASSES:
            return "OWL defined class (owl:hasValue on startsInArea)"
        if p == TG.startsInArea:
            return "property chain startsFrom o locatedIn"
        if p == TG.locatedIn:
            return "locatedIn is transitive"
        if p in (TG.peakNearTrek, TG.startingPointOf):
            return "owl:inverseOf"
        if p == TG.visitsVillage:
            return "rdfs:subPropertyOf (startsFrom/endsAt)"
        if p == RDF.type:
            return "rdfs:subClassOf / domain-range"
        return "OWL 2 RL reasoning"

    def fact(self, s, p, o):
        """Return a fact dict, or None if the triple is not a shown domain fact."""
        if p in HIDDEN or isinstance(s, Literal) or not str(s).startswith(str(TGD)):
            return None
        if p == RDF.type and (not str(o).startswith(str(TG)) or o in GENERIC_TYPES):
            return None
        if not (p == RDF.type or str(p).startswith(str(TG))):
            return None
        explicit = self.is_explicit((s, p, o))
        obj = self.name(o)
        if p in (TG.seasonStartMonth, TG.seasonEndMonth) and isinstance(o, Literal):
            obj = f"{o.toPython()} ({MONTHS[int(o.toPython())]})"
        text = f"{self.name(s)} -- {self.prop_name(p)} -- {obj}"
        f = dict(s=s, p=p, o=o, text=text, status="EXPLICIT" if explicit else "INFERRED",
                 why="stored in trailguard_data.ttl" if explicit else self.why_inferred(s, p, o), sources=[])
        if explicit and p != RDF.type:
            keys = self.g.value(s, TG.sourceKeys)
            if keys:
                f["sources"] = [k for k in str(keys).split(";") if k in self.sources]
        return f

    def facts_about(self, node):
        out = []
        for p, o in self.g.predicate_objects(node):
            f = self.fact(node, p, o)
            if f:
                out.append(f)
        order = {TG.startsFrom: 0, TG.endsAt: 1, TG.startsInArea: 2, TG.maxAltitude: 3, TG.durationDays: 4,
                 TG.seasonStartMonth: 5, TG.seasonEndMonth: 6, TG.hasDifficulty: 7, TG.inPermitZone: 8,
                 TG.traversesRange: 9, TG.hasHighestPoint: 10, TG.passesNearPeak: 11, RDF.type: 12}
        out.sort(key=lambda f: (order.get(f["p"], 20), self.prop_name(f["p"]), f["text"]))   # stable ids between runs
        return out

    def predicted_for(self, trek):
        return [dict(s=s, p=p, o=o, text=f"{self.name(s)} -- passes near peak -- {self.name(o)}",
                     status="PREDICTED", why=f"TransE link prediction, score {sc:.3f}; not verified", sources=[])
                for s, p, o, sc in self.predicted if s == trek]

    # ------------------------------------------------------------------ helpers
    def instances(self, cls):
        return sorted(set(self.g.subjects(RDF.type, cls)), key=self.name)

    def stats(self):
        return dict(asserted=len(self.asserted), reasoned=len(self.g), treks=len(self.instances(TG.Trek)),
                    peaks=len(self.instances(TG.Peak)), predicted_links=len(self.predicted))


@lru_cache(maxsize=1)
def load_kg():
    return KG()
