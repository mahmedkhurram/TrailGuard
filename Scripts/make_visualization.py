#!/usr/bin/env python3
"""Step 3: draw graph pictures from the RDF (supplement to the GraphDB visual graph screenshot)."""
from pathlib import Path
import networkx as nx, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from rdflib import Graph, Namespace, RDF, RDFS
ROOT = Path(__file__).resolve().parent.parent
TG = Namespace("http://trailguard.pk/ontology#"); TGD = Namespace("http://trailguard.pk/resource/")
g = Graph(); g.parse(ROOT/"Ontology"/"trailguard_ontology.ttl"); g.parse(ROOT/"RDF_Knowledge_Graph"/"trailguard_with_inferences.ttl")
lab = lambda n: str(g.value(n, RDFS.label) or str(n).split("/")[-1])

def draw(G, pos, colors, sizes, title, fname, elabels=None, figsize=(16, 10)):
    plt.figure(figsize=figsize); ax = plt.gca()
    nx.draw_networkx_edges(G, pos, alpha=0.35, arrows=True, arrowsize=8, width=0.8, ax=ax)
    nx.draw_networkx_nodes(G, pos, node_color=[colors[n] for n in G], node_size=[sizes[n] for n in G], ax=ax, edgecolors="#333", linewidths=0.5)
    nx.draw_networkx_labels(G, pos, labels={n: G.nodes[n]["label"] for n in G}, font_size=7, ax=ax)
    if elabels: nx.draw_networkx_edge_labels(G, pos, edge_labels=elabels, font_size=6, ax=ax)
    from matplotlib.lines import Line2D
    leg = [Line2D([0],[0],marker="o",color="w",markerfacecolor=c,markersize=9,label=l) for l,c in LEG.items()]
    ax.legend(handles=leg, loc="lower left", fontsize=8); ax.set_title(title, fontsize=13); ax.axis("off")
    plt.tight_layout(); plt.savefig(ROOT/"Visualization"/fname, dpi=140); plt.close()

LEG = {"Country/Region":"#9e9e9e","District":"#90caf9","Village":"#a5d6a7","Trek (Open zone)":"#fff176","Trek (Restricted, permit)":"#ef9a9a","Peak":"#ce93d8"}

# --- Figure 1: location hierarchy + treks -----------------------------------
G = nx.DiGraph(); colors = {}; sizes = {}
for cls, col, sz in ((TG.Country, LEG["Country/Region"], 900), (TG.Region, LEG["Country/Region"], 700), (TG.District, LEG["District"], 500), (TG.Village, LEG["Village"], 300)):
    for n in g.subjects(RDF.type, cls):
        if str(n).startswith(str(TGD)): G.add_node(n, label=lab(n)); colors[n] = col; sizes[n] = sz
for n in list(G): 
    for o in g.objects(n, TG.locatedIn):
        if o in G and (n, TG.locatedIn, o) in g and not (g.value(n, RDF.type) == TG.Village and o in g.subjects(RDF.type, TG.Region)):
            # keep only direct (asserted) hierarchy: village->district, district->region, region->country
            ty = {TG.Village: TG.District, TG.District: TG.Region, TG.Region: TG.Country}[[t for t in g.objects(n, RDF.type) if t in (TG.Village, TG.District, TG.Region)][0]]
            if (o, RDF.type, ty) in g: G.add_edge(n, o)
for t in g.subjects(RDF.type, TG.Trek):
    if not str(t).startswith(str(TGD)): continue
    G.add_node(t, label=lab(t).replace(" Trek", "")); restricted = (t, TG.inPermitZone, TGD.RestrictedZone) in g
    colors[t] = LEG["Trek (Restricted, permit)"] if restricted else LEG["Trek (Open zone)"]; sizes[t] = 260
    G.add_edge(t, g.value(t, TG.startsFrom))
pos = nx.kamada_kawai_layout(G.to_undirected())
draw(G, pos, colors, sizes, "TrailGuard-PK knowledge graph: where each trek starts (red = restricted zone, permit required - derived by rule R3)", "kg_overview_treks_locations.png")

# --- Figure 2: Hunza treks -> peaks -> range, with inferred types ---------------
H = nx.DiGraph(); colors = {}; sizes = {}; el = {}
hunza = [t for t in g.subjects(RDF.type, TG.HunzaTrek) if str(t).startswith(str(TGD))]
for t in hunza:
    risk = (t, RDF.type, TG.HighAltitudeRisk) in g
    H.add_node(t, label=lab(t).replace(" Trek","") + ("\n[HighAltitudeRisk]" if risk else "")); colors[t] = LEG["Trek (Open zone)"] if (t, TG.inPermitZone, TGD.OpenZone) in g else LEG["Trek (Restricted, permit)"]; sizes[t] = 700
    v = g.value(t, TG.startsFrom); H.add_node(v, label=lab(v)); colors[v] = LEG["Village"]; sizes[v] = 400; H.add_edge(t, v); el[(t, v)] = "startsFrom"
    for p in g.objects(t, TG.passesNearPeak):
        H.add_node(p, label=f"{lab(p)}\n{g.value(p, TG.elevation)} m"); colors[p] = LEG["Peak"]; sizes[p] = 500; H.add_edge(t, p); el[(t, p)] = "passesNearPeak"
d = TGD.Hunza; H.add_node(d, label="Hunza\n(district)"); colors[d] = LEG["District"]; sizes[d] = 800
for t in hunza:
    v = g.value(t, TG.startsFrom); H.add_edge(v, d); el[(v, d)] = "locatedIn"
pos = nx.spring_layout(H, seed=7, k=1.1)
draw(H, pos, colors, sizes, "Inferred class HunzaTrek (startsFrom o locatedIn property chain) and the peaks each Hunza trek passes", "kg_hunza_peaks_inference.png", el, (15, 9))
print("figures written")
