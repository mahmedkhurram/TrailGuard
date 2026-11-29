"""Query-time retrieval from the TrailGuard-PK knowledge graph.

User question -> entity linking + concept detection -> multi-hop expansion over the reasoned graph
(+ SPARQL aggregates, + TF-IDF fallback) -> numbered facts with provenance and reasoning paths.

Four retrievers are combined (see README / report section "Application architecture"):
  1. Entity linking: labels and aliases of treks, peaks, places, ranges, zones and difficulty levels are matched
     in the question (exact word match, then fuzzy match for typos).
  2. Concept detection: phrases such as "permit", "acclimatization", "beginner" select the rule-derived classes,
     so the inferred class members are retrieved.
  3. Multi-hop expansion: from each linked node the graph is walked 1-2 hops (trek -> village -> district,
     district <- startsInArea <- trek, peak <- passesNearPeak <- trek -> ...) and the paths are recorded.
  4. SPARQL aggregates for "average / how many / most" questions, and a TF-IDF search over entity descriptions
     when nothing is linked.
"""
import difflib
import re
from dataclasses import dataclass, field

from rdflib import RDF, Literal
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from kg import TG, KG

MAX_FACTS = 300
LINKABLE = [TG.Trek, TG.Peak, TG.Pass, TG.Lake, TG.Campsite, TG.Plateau, TG.Village, TG.District, TG.Region,
            TG.Country, TG.MountainRange, TG.PermitZone, TG.DifficultyLevel]
CONCEPTS = {  # phrase (normalised) -> class whose (inferred) members are retrieved
    "high altitude": TG.HighAltitudeRisk, "acclimat": TG.HighAltitudeRisk, "altitude sickness": TG.HighAltitudeRisk,
    "altitude risk": TG.HighAltitudeRisk, "ams": TG.HighAltitudeRisk,
    "extreme altitude": TG.ExtremeAltitudeRisk, "extreme": TG.ExtremeAltitudeRisk,
    "permit": TG.PermitRequiredTrek, "restricted": TG.PermitRequiredTrek,
    "beginner": TG.BeginnerFriendlyTrek, "novice": TG.BeginnerFriendlyTrek, "first trek": TG.BeginnerFriendlyTrek,
    "no experience": TG.BeginnerFriendlyTrek, "no altitude experience": TG.BeginnerFriendlyTrek,
    "family": TG.BeginnerFriendlyTrek, "hunza trek": TG.HunzaTrek, "chitral trek": TG.ChitralTrek,
}
AGG_WORDS = (" average", " mean ", " how many", " number of", " count", " most treks", " the most", " fewest", " total")
CORE_TREK_PROPS = {TG.startsFrom, TG.maxAltitude, TG.durationDays, TG.seasonStartMonth, TG.seasonEndMonth,
                   TG.hasDifficulty, TG.inPermitZone, TG.traversesRange, TG.requiresPermit, TG.requiresAcclimatization}
RULE_TYPES = {TG.HighAltitudeRisk, TG.ExtremeAltitudeRisk, TG.PermitRequiredTrek, TG.BeginnerFriendlyTrek,
              TG.HunzaTrek, TG.ChitralTrek, TG.GilgitBaltistanTrek}


def norm(s):
    s = s.lower().replace("&", " and ").replace("’", "'")
    s = re.sub(r"[^a-z0-9]+", " ", s)
    return f" {s.strip()} "


def aliases(label, is_trek):
    out = {label}
    base = re.sub(r"\s*\(.*?\)\s*", " ", label).strip()
    out.add(base)
    for inner in re.findall(r"\((.*?)\)", label):
        if len(inner) > 4:
            out.add(inner)
    if is_trek:
        for suf in (" Trek", " Hike", " Crossing"):
            if base.endswith(suf):
                out.add(base[: -len(suf)])
    return {a for a in out if len(a) >= 2}


def trek_aliases(kg):
    """Aliases for every trek, plus short forms ("Fairy Meadows", "Snow Lake") taken from names joined by
    'and', as long as the short form is not already a name of a different trek."""
    base = {t: aliases(kg.name(t), True) for t in kg.instances(TG.Trek)}
    owner = {}
    for t, al in base.items():
        for a in al:
            owner.setdefault(norm(a), set()).add(t)
    for t in base:
        core = re.sub(r"\s*\(.*?\)\s*", " ", kg.name(t)).strip()
        core = re.sub(r" (Trek|Hike|Crossing)$", "", core)
        for part in core.split(" and "):
            part = part.strip()
            if len(part) >= 6 and owner.get(norm(part), {t}) == {t} and part != core:
                base[t].add(part); base[t].add(part + " trek")
    return base


@dataclass
class Retrieval:
    question: str
    linked: list = field(default_factory=list)       # (matched text, entity label, kind)
    concepts: list = field(default_factory=list)     # class labels
    facts: list = field(default_factory=list)        # dicts with id, status, why, text, sources
    paths: list = field(default_factory=list)        # human-readable multi-hop paths
    aggregates: list = field(default_factory=list)   # dicts with id, text
    method: list = field(default_factory=list)       # which retrievers fired

    @property
    def empty(self):
        return not self.facts and not self.aggregates


class Retriever:
    def __init__(self, kg: KG):
        self.kg = kg
        self.alias_index = []                       # (normalised alias, node, kind)
        trek_al = trek_aliases(kg)
        for cls in LINKABLE:
            for n in kg.instances(cls):
                for a in (trek_al[n] if cls == TG.Trek else aliases(kg.name(n), False)):
                    self.alias_index.append((norm(a), n, str(cls).split("#")[-1]))
        self.alias_index.sort(key=lambda x: -len(x[0]))
        # TF-IDF documents: one per trek / peak / place, made of its verbalised facts
        self.doc_nodes, docs = [], []
        for cls in (TG.Trek, TG.Peak, TG.Village, TG.District, TG.MountainRange):
            for n in kg.instances(cls):
                self.doc_nodes.append(n)
                docs.append(" ".join(f["text"] for f in kg.facts_about(n)))
        self.tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2)).fit(docs)
        self.doc_matrix = self.tfidf.transform(docs)

    # ------------------------------------------------------------------ linking
    def link(self, q):
        nq, taken, found = norm(q), [], []
        for a, node, kind in self.alias_index:           # longest alias first; overlapping shorter ones skipped
            for m in re.finditer(re.escape(a), nq):
                span = (m.start() + 1, m.end() - 1)          # ignore the padding spaces shared by neighbours
                if any(s < span[1] and span[0] < e for s, e in taken):
                    if not any(n == node for _, n, _ in found):
                        # same span, different node (e.g. "K2 Base Camp" = trek alias and campsite): keep both
                        if any((s, e) == span for s, e in taken):
                            found.append((a.strip(), node, kind))
                    continue
                taken.append(span)
                found.append((a.strip(), node, kind))
        if not found:                                     # fuzzy match (typos such as "Rakaposhy")
            words = nq.split()
            names = {}
            for a, node, kind in self.alias_index:
                if len(a.strip()) >= 5:
                    names.setdefault(a.strip(), []).append((node, kind))
            cands = []
            for k in range(1, 6):
                for i in range(len(words) - k + 1):
                    g = " ".join(words[i:i + k])
                    if len(g) < 5:
                        continue
                    for m in difflib.get_close_matches(g, list(names), n=1, cutoff=0.88):
                        cands.append((difflib.SequenceMatcher(None, g, m).ratio(), k, i, m))
            used = set()
            for ratio, k, i, m in sorted(cands, key=lambda c: (-c[1], -c[0])):   # longest span first
                span = set(range(i, i + k))
                if span & used:
                    continue
                used |= span
                for node, kind in names[m]:
                    found.append((m, node, kind))
        uniq = {}
        for a, node, kind in found:
            uniq.setdefault(node, (a, node, kind))
        return list(uniq.values())

    def concepts(self, q):
        nq = norm(q)
        hits = []
        for phrase, cls in CONCEPTS.items():
            if f" {phrase}" in nq and cls not in hits:
                hits.append(cls)
        if TG.ExtremeAltitudeRisk in hits and TG.HighAltitudeRisk in hits and " extreme" not in nq:
            hits.remove(TG.ExtremeAltitudeRisk)
        return hits

    # ------------------------------------------------------------------ expansion
    def trek_card(self, trek, want_peaks, want_end, slim=False, nq=""):
        kg, out = self.kg, []
        props = set(CORE_TREK_PROPS)
        if slim:
            month = any(f" {m.lower()}" in nq for m in ("January February March April May June July August "
                                                          "September October November December season month").split())
            if not month:
                props -= {TG.seasonStartMonth, TG.seasonEndMonth}
            if " range" not in nq:
                props.discard(TG.traversesRange)
            if not any(w in nq for w in (" village", " start", " begin")):
                props.discard(TG.startsFrom)
            if not any(w in nq for w in (" day", " long", " duration", " week")):
                props.discard(TG.durationDays)
        for f in kg.facts_about(trek):
            p, o = f["p"], f["o"]
            if p in props or (p == RDF.type and o in RULE_TYPES):
                out.append(f)
            elif p == TG.startsInArea and (o, RDF.type, TG.District) in kg.g:
                out.append(f)
            elif p in (TG.passesNearPeak, TG.hasHighestPoint) and want_peaks:
                out.append(f)
            elif p == TG.endsAt and want_end:
                out.append(f)
        if want_peaks:
            for peak in kg.g.objects(trek, TG.passesNearPeak):
                out += [f for f in kg.facts_about(peak) if f["p"] in (TG.elevation, TG.inRange)]
        return out

    def retrieve(self, question):
        kg, r = self.kg, Retrieval(question)
        nq = norm(question)
        want_peaks = any(w in nq for w in (" peak", " mountain", " summit", " elevation", " view", " see ", " 6000", " 7000", " 8000"))
        want_end = any(w in nq for w in (" end", " finish", " exit", " return"))
        is_agg = any(w in nq for w in AGG_WORDS)
        facts, seen = [], set()

        def add(fs):
            for f in fs:
                key = (f["s"], f["p"], f["o"], f["status"])
                if key not in seen:
                    seen.add(key); facts.append(f)

        linked = self.link(question)
        r.linked = [(a, kg.name(n), kind) for a, n, kind in linked]
        classes = self.concepts(question)
        r.concepts = [kg.name(c) for c in classes]
        named_treks = [n for _, n, kind in linked if kind == "Trek"]
        many = False

        treks = []
        for _, node, kind in linked:
            if kind == "Trek":
                treks.append(node)
                add(kg.facts_about(node))
                if want_peaks or len(named_treks) <= 3:
                    add(kg.predicted_for(node))       # labelled PREDICTED, never stated as fact
                for v in kg.g.objects(node, TG.startsFrom):
                    for d in kg.g.objects(v, TG.locatedIn):
                        if (d, RDF.type, TG.District) in kg.g:
                            r.paths.append(f"{kg.name(node)} --startsFrom--> {kg.name(v)} --locatedIn--> {kg.name(d)}")
                for peak in kg.g.objects(node, TG.passesNearPeak):
                    add([f for f in kg.facts_about(peak) if f["p"] in (TG.elevation, TG.inRange)])
                for hp in kg.g.objects(node, TG.hasHighestPoint):
                    add([f for f in kg.facts_about(hp) if f["p"] in (TG.elevation, RDF.type)])
            elif kind in ("Village", "District", "Region", "Country"):
                add([f for f in kg.facts_about(node) if f["p"] in (TG.locatedIn, RDF.type)])
                for t in sorted(set(kg.g.subjects(TG.startsInArea, node)) | set(kg.g.subjects(TG.startsFrom, node)), key=kg.name):
                    treks.append(t)
                    via = next(iter(kg.g.objects(t, TG.startsFrom)), None)
                    if kind != "Country":
                        r.paths.append(f"{kg.name(t)} --startsFrom--> {kg.name(via)} --locatedIn+--> {kg.name(node)}"
                                       if via != node else f"{kg.name(t)} --startsFrom--> {kg.name(node)}")
            elif kind == "Peak":
                add(kg.facts_about(node))
                for t in sorted(kg.g.subjects(TG.passesNearPeak, node), key=kg.name):
                    treks.append(t)
                    r.paths.append(f"{kg.name(node)} <--passesNearPeak-- {kg.name(t)}")
            elif kind == "MountainRange":
                for t in sorted(kg.g.subjects(TG.traversesRange, node), key=kg.name):
                    treks.append(t)
                if want_peaks:
                    for p in kg.g.subjects(TG.inRange, node):
                        add([f for f in kg.facts_about(p) if f["p"] in (TG.elevation, TG.inRange)])
            elif kind in ("PermitZone", "DifficultyLevel"):
                prop = TG.inPermitZone if kind == "PermitZone" else TG.hasDifficulty
                treks += sorted(kg.g.subjects(prop, node), key=kg.name)
            else:                                         # pass / lake / campsite / plateau
                add(kg.facts_about(node))
                for t in sorted(kg.g.subjects(TG.hasHighestPoint, node), key=kg.name):
                    treks.append(t)
                    r.paths.append(f"{kg.name(t)} --hasHighestPoint--> {kg.name(node)}")
        for cls in (classes if not named_treks else []):   # a named trek already carries its inferred classes
            members = kg.instances(cls)
            treks += members
            r.paths.append(f"{len(members)} treks are inferred members of '{kg.name(cls)}'")
        if linked: r.method.append("entity linking + multi-hop expansion")
        if classes and not named_treks: r.method.append("concept -> inferred class members")

        if is_agg:
            r.aggregates = self.aggregates(nq)
            if r.aggregates:
                r.method.append("SPARQL aggregate")

        # generic category questions with nothing specific linked ("which peaks...", "which trek is longest")
        if not treks and not linked and not r.aggregates:
            if " peak" in nq:
                for p in kg.instances(TG.Peak):
                    add([f for f in kg.facts_about(p) if f["p"] in (TG.peakNearTrek, TG.elevation)])
                r.method.append("all peak -> trek links (inverse property peakNearTrek)")
            elif any(w in nq for w in (" trek", " hike", " route")):
                treks = kg.instances(TG.Trek)
                r.method.append("all trek descriptions")

        treks = list(dict.fromkeys(treks))
        slim = len(treks) > 12                            # many treks: keep only the properties the question needs
        for t in treks:
            add(self.trek_card(t, want_peaks, want_end, slim, nq))

        if not facts and not r.aggregates:                # lexical fallback
            sims = cosine_similarity(self.tfidf.transform([question]), self.doc_matrix)[0]
            best = sims.argsort()[::-1][:4]
            for i in best:
                if sims[i] >= 0.12:
                    add(kg.facts_about(self.doc_nodes[i]))
            if facts:
                r.method.append("TF-IDF over entity descriptions")

        facts = facts[:MAX_FACTS]
        for i, f in enumerate(facts, 1):
            f["id"] = f"F{i}"
        r.facts = facts
        r.paths = list(dict.fromkeys(r.paths))[:40]
        return r

    # ------------------------------------------------------------------ SPARQL aggregates
    def aggregates(self, nq):
        dims = []
        if " range" in nq or "karakoram" in nq or "hindu kush" in nq or "himalaya" in nq:
            dims.append(("mountain range", "tg:traversesRange"))
        if " difficult" in nq or " level" in nq:
            dims.append(("difficulty level", "tg:hasDifficulty"))
        if " zone" in nq or " permit" in nq:
            dims.append(("permit zone", "tg:inPermitZone"))
        if " district" in nq:
            dims.append(("start district", "tg:startsInArea"))
        out = []
        for name, prop in dims:
            extra = "?g a tg:District ." if prop == "tg:startsInArea" else ""
            q = f"""PREFIX tg: <http://trailguard.pk/ontology#> PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
            SELECT ?gl (COUNT(?t) AS ?n) (AVG(?a) AS ?avgA) (MAX(?a) AS ?maxA) (AVG(?d) AS ?avgD) WHERE {{
              ?t a tg:Trek ; {prop} ?g ; tg:maxAltitude ?a ; tg:durationDays ?d . ?g rdfs:label ?gl . {extra} }}
            GROUP BY ?gl ORDER BY DESC(?n)"""
            for row in self.kg.g.query(q):
                out.append(f"treks grouped by {name}: {row.gl} -> {row.n} treks, average maximum altitude "
                           f"{round(float(row.avgA))} m, highest maximum altitude {row.maxA} m, "
                           f"average duration {round(float(row.avgD), 1)} days")
        return [dict(id=f"A{i}", text=t, status="COMPUTED", why="SPARQL GROUP BY over the reasoned graph")
                for i, t in enumerate(out, 1)]


def format_context(r: Retrieval):
    lines = []
    for a in r.aggregates:
        lines.append(f"{a['id']} [COMPUTED by SPARQL aggregate] {a['text']}")
    sourced = set()
    for f in r.facts:
        tag = {"EXPLICIT": "EXPLICIT", "INFERRED": f"INFERRED via {f['why']}",
               "PREDICTED": f"PREDICTED, not verified ({f['why']})"}[f["status"]]
        src = ""
        if f.get("sources") and f["s"] not in sourced:      # cite a trek's sources once, on its first fact
            sourced.add(f["s"]); src = f" (sources: {', '.join(f['sources'])})"
        lines.append(f"{f['id']} [{tag}] {f['text']}{src}")
    return "\n".join(lines)
