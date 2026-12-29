# L3 many-mode harmonic coupling: pre-#1292 (dense C) against main (sparse C)

Host: m6i.4xlarge (Intel(R) Xeon(R) Platinum 8375C CPU @ 2.90GHz), 16 vCPU / 8 cores. One cold solve per row: full current, 0 deg, zero initial guess.

| case | level | constraints | build | C | Newton | wall s | user s | peak RSS MiB | T_arkkio N m | status |
|---|---|---|---|---|---|---|---|---|---|---|
| smoke | 0 | 120 | main | sparse | 9 | 0.34 | 0.3 | 20.7 | 0.000011905 | tolerance |
| smoke | 0 | 120 | pre | dense | 9 | 0.80 | 0.8 | 23.7 | 0.000011905 | tolerance |
| h45 | 3 | 16 | main | sparse | 12 | 21.57 | 68.3 | 557.2 | 1.554710692 | tolerance |
| h45 | 3 | 16 | pre | dense | 12 | 39.74 | 268.0 | 593.7 | 1.554710692 | tolerance |
| h381 | 3 | 128 | main | sparse | 12 | 50.95 | 212.1 | 778.7 | 1.556913992 | tolerance |
| h381 | 3 | 128 | pre | dense | 12 | 112.12 | 267.3 | 918.3 | 1.556913992 | tolerance |
| hall | 3 | 960 | main | sparse | 12 | 160.35 | 454.2 | 2606.9 | 1.556913999 | tolerance |
| hall | 3 | 960 | pre | dense | 12 | 3474.86 | 3752.6 | 3598.6 | 1.556913999 | tolerance |

Ratios are `pre` (dense) over `main` (sparse).

| case | wall ratio | peak RSS ratio | RSS saved MiB | same Newton its | rel dT_arkkio |
|---|---|---|---|---|---|
| smoke | 2.362 | 1.143 | 3.0 | True | 0.00e+00 |
| h45 | 1.842 | 1.065 | 36.4 | True | 0.00e+00 |
| h381 | 2.201 | 1.179 | 139.7 | True | 0.00e+00 |
| hall | 21.670 | 1.380 | 991.7 | True | 0.00e+00 |
