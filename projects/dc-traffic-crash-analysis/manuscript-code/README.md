# DC traffic crash severity, hotspots and automated enforcement

Analysis code for: Aaquil, I.M. (2026). Beyond crash counts: severity, vulnerable road users and automated enforcement in U.S. cities, with evidence from Washington, DC, Chicago and New York City.

Author: Ibrahima M. Aaquil (aaquil@cua.edu). Licence: MIT, copyright (c) 2026 Ibrahima M. Aaquil.
If you use this code, please cite the paper above.

Run order: prep.py -> did_build.py (helper) / did2_build.py -> did2_est.py -> models.py -> ml_extra.py -> hot.py -> figs.py / figs2.py.
Inputs (public DC Open Data): crash file, weather-merged crash file, automated traffic enforcement table. Paths at the top of each script must be edited.
Additional scripts: extra2.py (more algorithms, ordered logit, empirical-Bayes hotspots), extra3.py (learning curve, cross-ward transfer, rolling-origin validation, calibration by ward, power), new3.py (vulnerable road users, screening validity, 2020 analysis).

The scripts need only crash-level fields (date, location, vehicles, pedestrians, cyclists, injury counts) and, for the camera analysis, site coordinates and activation dates, so they can be adapted to other cities' data.

Replication in other cities: replication/dl.py downloads the public Chicago and New York City crash files (Socrata API), prep_city.py harmonises fields for dc, chi and nyc, and replicate.py runs the harmonised prediction, hotspot, screening and 2020 analyses (python replicate.py chi|nyc|dc). forecast.py is the location-level next-year forecasting analysis.
