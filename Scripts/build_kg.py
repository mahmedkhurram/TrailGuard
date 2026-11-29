#!/usr/bin/env python3
"""Step 1: clean + validate the CSVs in ../Dataset and convert them to RDF/Turtle (A-Box).
Usage:  python build_kg.py        (needs: pandas, rdflib)
Output: ../RDF_Knowledge_Graph/trailguard_data.ttl  and  ../Dataset/cleaning_log.txt
"""
import re, sys
from pathlib import Path
import pandas as pd
from rdflib import Graph, Namespace, Literal, RDF, RDFS, XSD

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "Dataset"
TG = Namespace("http://trailguard.pk/ontology#")
TGD = Namespace("http://trailguard.pk/resource/")
log = []

def slug(s):
    s = re.sub(r"\(.*?\)", "", str(s))          # drop bracketed alt names
    s = re.sub(r"[^A-Za-z0-9]+", "_", s).strip("_")
    return s

def clean(df, name):
    n0 = len(df)
    df = df.copy()
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].str.strip()
    df = df.drop_duplicates(subset=["id"])
    log.append(f"{name}: {n0} rows read, {len(df)} after trimming whitespace and removing duplicate ids")
    return df

places = clean(pd.read_csv(D / "places.csv", dtype=str), "places.csv")
peaks = clean(pd.read_csv(D / "peaks.csv", dtype=str), "peaks.csv")
feats = clean(pd.read_csv(D / "features.csv", dtype=str), "features.csv")
treks = clean(pd.read_csv(D / "treks.csv", dtype=str), "treks.csv")

# ---- validation (referential integrity + numeric ranges) ------------------
place_ids = set(places.id); peak_ids = set(peaks.id); feat_ids = set(feats.id)
ranges = {"Karakoram": "Karakoram", "HinduKush": "Hindu Kush", "Himalaya": "Himalaya (Western)"}
errors = []
for _, r in places.iterrows():
    if isinstance(r.located_in, str) and r.located_in not in place_ids:
        errors.append(f"place {r.id}: unknown located_in {r.located_in}")
for _, r in pd.concat([peaks, feats]).iterrows():
    if r["range"] not in ranges: errors.append(f"{r.id}: unknown range {r['range']}")
    if not (100 < int(r.elevation_m) < 9000): errors.append(f"{r.id}: elevation out of range")
for _, t in treks.iterrows():
    if t.start_village not in place_ids: errors.append(f"{t.id}: unknown start_village {t.start_village}")
    if isinstance(t.end_village, str) and t.end_village not in place_ids: errors.append(f"{t.id}: unknown end_village")
    if isinstance(t.highest_point, str) and t.highest_point not in feat_ids: errors.append(f"{t.id}: unknown highest_point {t.highest_point}")
    if t.range not in ranges: errors.append(f"{t.id}: unknown range")
    if t.zone not in ("Open", "Restricted", "Closed"): errors.append(f"{t.id}: bad zone")
    if t.difficulty not in ("Easy", "Moderate", "Hard", "Very Hard"): errors.append(f"{t.id}: bad difficulty")
    if not (1 <= int(t.season_start_month) <= int(t.season_end_month) <= 12): errors.append(f"{t.id}: bad season")
    if isinstance(t.near_peaks, str):
        for p in t.near_peaks.split(";"):
            if p not in peak_ids: errors.append(f"{t.id}: unknown peak {p}")
    # consistency check: highest feature elevation should not exceed trek max altitude
    if isinstance(t.highest_point, str):
        fe = int(feats.set_index("id").loc[t.highest_point, "elevation_m"])
        if fe != int(t.max_altitude_m): errors.append(f"{t.id}: max_altitude {t.max_altitude_m} != highest_point elevation {fe}")
if errors:
    print("VALIDATION ERRORS:"); [print(" -", e) for e in errors]; sys.exit(1)
log.append("validation passed: all foreign keys resolve; elevations, seasons, zones and difficulty values are in range; "
           "trek max altitude equals its highest point elevation wherever a highest point is given")

# ---- RDF construction ------------------------------------------------------
g = Graph(); g.bind("tg", TG); g.bind("tgd", TGD)
def uri(i): return TGD[slug(i)]
def lit_int(v): return Literal(int(v), datatype=XSD.integer)

for k, lab in ranges.items():
    g.add((uri(k), RDF.type, TG.MountainRange)); g.add((uri(k), RDFS.label, Literal(lab)))
for z in ("Open", "Restricted", "Closed"):
    g.add((TGD[f"{z}Zone"], RDF.type, TG.PermitZone)); g.add((TGD[f"{z}Zone"], RDFS.label, Literal(f"{z} zone")))
for rank, d in enumerate(("Easy", "Moderate", "Hard", "Very Hard"), start=1):
    u = TGD[slug(d)]
    g.add((u, RDF.type, TG.DifficultyLevel)); g.add((u, RDFS.label, Literal(d)))
    g.add((u, TG.difficultyRank, lit_int(rank)))

for _, r in places.iterrows():
    u = uri(r.id); g.add((u, RDF.type, TG[r.type])); g.add((u, RDFS.label, Literal(r.label)))
    if isinstance(r.located_in, str): g.add((u, TG.locatedIn, uri(r.located_in)))

for _, r in peaks.iterrows():
    u = uri(r.id); g.add((u, RDF.type, TG.Peak)); g.add((u, RDFS.label, Literal(r.label)))
    g.add((u, TG.elevation, lit_int(r.elevation_m))); g.add((u, TG.inRange, uri(r["range"])))
for _, r in feats.iterrows():
    u = uri(r.id); g.add((u, RDF.type, TG[r.type])); g.add((u, RDFS.label, Literal(r.label)))
    g.add((u, TG.elevation, lit_int(r.elevation_m))); g.add((u, TG.inRange, uri(r["range"])))

for _, t in treks.iterrows():
    u = uri(t.label)
    g.add((u, RDF.type, TG.Trek)); g.add((u, RDFS.label, Literal(t.label)))
    g.add((u, TG.startsFrom, uri(t.start_village)))
    if isinstance(t.end_village, str): g.add((u, TG.endsAt, uri(t.end_village)))
    g.add((u, TG.traversesRange, uri(t.range)))
    g.add((u, TG.inPermitZone, TGD[f"{t.zone}Zone"]))
    g.add((u, TG.hasDifficulty, TGD[slug(t.difficulty)]))
    g.add((u, TG.maxAltitude, lit_int(t.max_altitude_m)))
    g.add((u, TG.durationDays, lit_int(t.duration_days)))
    g.add((u, TG.seasonStartMonth, lit_int(t.season_start_month)))
    g.add((u, TG.seasonEndMonth, lit_int(t.season_end_month)))
    if isinstance(t.highest_point, str): g.add((u, TG.hasHighestPoint, uri(t.highest_point)))
    if isinstance(t.near_peaks, str):
        for p in t.near_peaks.split(";"): g.add((u, TG.passesNearPeak, uri(p)))
    g.add((u, TG.sourceKeys, Literal(t.source_keys)))
    g.add((u, TG.fieldsToVerify, Literal(t.fields_to_verify)))

out = ROOT / "RDF_Knowledge_Graph" / "trailguard_data.ttl"
g.serialize(out, format="turtle")
log.append(f"RDF written: {len(g)} instance (A-Box) triples -> {out.name}")
(D / "cleaning_log.txt").write_text("\n".join(log) + "\n")
print("\n".join(log))

# ---- single-file version for Protege (ontology + OWL 2 DL axioms + data) ----
allg = Graph()
for f in (ROOT / "Ontology" / "trailguard_ontology.ttl", ROOT / "Ontology" / "trailguard_dl_axioms.ttl", out):
    allg.parse(f)
allg.serialize(ROOT / "Ontology" / "trailguard_protege_all_in_one.ttl", format="turtle")
print(f"Protege file written: {len(allg)} triples -> trailguard_protege_all_in_one.ttl")
