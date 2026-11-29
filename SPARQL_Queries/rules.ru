PREFIX tg:  <http://trailguard.pk/ontology#>
PREFIX tgd: <http://trailguard.pk/resource/>
PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>

# ---------------------------------------------------------------------------
# TrailGuard-PK rule layer (run AFTER OWL2-RL reasoning, or as SPARQL Updates in GraphDB).
# Each rule derives facts that are never stored in the data.
# ---------------------------------------------------------------------------

# R1  maximum altitude >= 3500 m  =>  HighAltitudeRisk trek that requires acclimatization
INSERT { ?t a tg:HighAltitudeRisk ; tg:requiresAcclimatization true . }
WHERE  { ?t a tg:Trek ; tg:maxAltitude ?a . FILTER(?a >= 3500) } ;

# R2  maximum altitude >= 5500 m  =>  ExtremeAltitudeRisk (subclass of HighAltitudeRisk)
INSERT { ?t a tg:ExtremeAltitudeRisk . }
WHERE  { ?t a tg:Trek ; tg:maxAltitude ?a . FILTER(?a >= 5500) } ;

# R3  trek in a Restricted zone  =>  permit required
INSERT { ?t a tg:PermitRequiredTrek ; tg:requiresPermit true . }
WHERE  { ?t a tg:Trek ; tg:inPermitZone tgd:RestrictedZone . } ;

# R4  not HighAltitudeRisk and graded Easy or Moderate  =>  BeginnerFriendlyTrek
INSERT { ?t a tg:BeginnerFriendlyTrek . }
WHERE  {
  ?t a tg:Trek ; tg:hasDifficulty ?d . ?d tg:difficultyRank ?rk . FILTER(?rk <= 2)
  FILTER NOT EXISTS { ?t a tg:HighAltitudeRisk }
}
