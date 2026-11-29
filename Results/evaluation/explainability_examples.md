## Example 1: Which treks start from a village in Hunza and pass a peak above 6,000 m?

**Linked:** Hunza; **concepts:** none; **retrievers:** entity linking + multi-hop expansion

**Reasoning paths:**
- Batura Glacier Trek --startsFrom--> Gulmit --locatedIn+--> Hunza
- Boesam Pir and Chapchingal Pass Trek --startsFrom--> Shimshal --locatedIn+--> Hunza
- Borith Lake Hike --startsFrom--> Gulmit --locatedIn+--> Hunza
- Shimshal Pass Trek --startsFrom--> Shimshal --locatedIn+--> Hunza
- Ultar Meadows Trek --startsFrom--> Karimabad --locatedIn+--> Hunza

**Explicit knowledge cited:**
- F4: Batura Glacier Trek -- starts from -- Gulmit (stored in trailguard_data.ttl)
- F13: Batura Glacier Trek -- passes near peak -- Batura Sar (stored in trailguard_data.ttl)
- F14: Batura Glacier Trek -- passes near peak -- Passu Sar (stored in trailguard_data.ttl)
- F15: Batura Glacier Trek -- passes near peak -- Shispare (stored in trailguard_data.ttl)
- F20: Passu Sar -- elevation (m) -- 7476 (stored in trailguard_data.ttl)
- F22: Batura Sar -- elevation (m) -- 7795 (stored in trailguard_data.ttl)
- F24: Shispare -- elevation (m) -- 7611 (stored in trailguard_data.ttl)
- F69: Ultar Meadows Trek -- starts from -- Karimabad (stored in trailguard_data.ttl)

**Inferred knowledge cited:**
- F5: Batura Glacier Trek -- starts in area -- Hunza (property chain startsFrom o locatedIn)

**Generated text (LLM, openrouter/free), status grounded:**

> **Batura Glacier Trek** and **Ultar Meadows Trek** start from settlements in Hunza and pass near peaks above 6,000 m.
> 
> - **Batura Glacier Trek** starts from Gulmit [F4] in Hunza [F5], and passes near Batura Sar (7,795 m) [F13, F22], Passu Sar (7,476 m) [F14, F20], and Shispare (7,611 m) [F15, F24].
> - **Ultar Meadows Trek** starts from Karimabad [F69]

## Example 2: I have 8 days in July and no altitude experience: which treks suit me?

**Linked:** none; **concepts:** Beginner-friendly trek; **retrievers:** concept -> inferred class members

**Reasoning paths:**
- 2 treks are inferred members of 'Beginner-friendly trek'

**Explicit knowledge cited:**
- F3: Borith Lake Hike -- maximum altitude (m) -- 2600 (stored in trailguard_data.ttl)
- F4: Borith Lake Hike -- typical duration (days) -- 1 (stored in trailguard_data.ttl)
- F5: Borith Lake Hike -- best season start month (1-12) -- 4 (April) (stored in trailguard_data.ttl)
- F6: Borith Lake Hike -- best season end month (1-12) -- 10 (October) (stored in trailguard_data.ttl)
- F7: Borith Lake Hike -- has difficulty -- Easy (stored in trailguard_data.ttl)

**Generated text (LLM, openrouter/free), status grounded:**

> Borith Lake Hike.  
> 
> [F4] typical duration = 1 day (≤ 8 days)  
> [F7] difficulty = Easy (suitable for no altitude experience)  
> [F3] maximum altitude = 2600 m (lower than Ultar’s 3270 m)  
> [F5] best season start month = 4 (April) and [F6] end month = 10 (October) – July (month 7) falls within this range.

## Example 3: Which other peaks might be visible on the Batura Glacier Trek?

**Linked:** Batura Glacier Trek; **concepts:** none; **retrievers:** entity linking + multi-hop expansion

**Reasoning paths:**
- Batura Glacier Trek --startsFrom--> Gulmit --locatedIn--> Hunza

**Explicit knowledge cited:**
- F1: Batura Glacier Trek -- starts from -- Gulmit (stored in trailguard_data.ttl)
- F2: Batura Glacier Trek -- ends at -- Passu (stored in trailguard_data.ttl)
- F12: Batura Glacier Trek -- traverses range -- Karakoram (stored in trailguard_data.ttl)
- F13: Batura Glacier Trek -- passes near peak -- Batura Sar (stored in trailguard_data.ttl)
- F14: Batura Glacier Trek -- passes near peak -- Passu Sar (stored in trailguard_data.ttl)
- F15: Batura Glacier Trek -- passes near peak -- Shispare (stored in trailguard_data.ttl)
- F26: Passu Sar -- elevation (m) -- 7476 (stored in trailguard_data.ttl)
- F27: Passu Sar -- in range -- Karakoram (stored in trailguard_data.ttl)
- F28: Batura Sar -- elevation (m) -- 7795 (stored in trailguard_data.ttl)
- F29: Batura Sar -- in range -- Karakoram (stored in trailguard_data.ttl)
- F30: Shispare -- elevation (m) -- 7611 (stored in trailguard_data.ttl)
- F31: Shispare -- in range -- Karakoram (stored in trailguard_data.ttl)

**Predicted (not confirmed) cited:**
- F23: Batura Glacier Trek -- passes near peak -- Ultar Sar (TransE link prediction, score -0.307; not verified)
- F24: Batura Glacier Trek -- passes near peak -- Bublimating (Lady Finger) (TransE link prediction, score -0.329; not verified)
- F25: Batura Glacier Trek -- passes near peak -- Malubiting (TransE link prediction, score -0.399; not verified)

**Generated text (LLM, openrouter/free), status insufficient (LLM judged the retrieved facts not enough):**

> INSUFFICIENT EVIDENCE: the knowledge graph does not contain any "visible from" / sightline relation for the Batura Glacier Trek.
> 
> Related facts the graph does contain — peaks the trek is recorded as passing near:
> 
> Confirmed
> - Batura Sar (7795 m, Karakoram) [F13, F28, F29]
> - Passu Sar (7476 m, Karakoram) [F14, F26, F27]
> - Shispare (7611 m, Karakoram) [F15, F30, F31]
> 
> Predicted, not confirmed (TransE link prediction, not verified — do not treat as fact)
> - Ultar Sar [F23]
> - Bublimating (Lady Finger) [F24]
> - Malubiting [F25]
> 
> Context: the trek traverses the Karakoram [F12], starts from Gulmit and ends at Passu [F1, F2], max altitude 4733 m over 16 days, Hard, open zone, best June–September [
