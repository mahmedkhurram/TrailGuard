# Data changes in Iteration 2

Corrections from the Iteration 1 verification pass (`verification_findings.csv`):

| Trek | Field | Iteration 1 | Iteration 2 | Source |
|---|---|---|---|---|
| T07 Deosai Plains Crossing | end village | Chillim | Skardu (new place `SkarduTown`, in new district `SkarduDistrict`) | Ministry of Tourism route list (SummitPost, Trekking in Pakistan) |
| T10 Batura Glacier Trek | end village | Gulmit | Passu (new place, in Hunza) | Ministry of Tourism route list (SummitPost, Trekking in Pakistan) |
| T23 Ultar Meadows Trek | max altitude / Ultar Meadows elevation | 3,300 m | 3,270 m | hunzaguidespakistan.com operator page |

Not changed, with reasons:
- T05 Fairy Meadows and Nanga Parbat Base Camp: sources give 3,900 to 4,000 m for the base camp, but the stored highest point is Beyal Camp (3,700 m). The base camp is not yet a feature in the data, so the value is kept and the conflict is reported. It does not change any rule result (HighAltitudeRisk either way).
- T14 Daintar Pass: sources disagree (4,500 / 4,636 / 5,000 m, Karakoram or Hindu Kush). 4,500 m is kept and the conflict is reported.

None of the corrections changes a HighAltitudeRisk, permit or beginner classification.
