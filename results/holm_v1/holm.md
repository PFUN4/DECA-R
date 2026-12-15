# Holm-adjusted paired-bootstrap tests (mean of 7 classes, AMOTA points)

## gapfill (I1 - I0) (9 tests)

| Comparison | Delta | 95% CI | p | p (Holm) | Holm sig. |
|---|---|---|---|---|---|
| Released greedy / PCP-MV | +2.24 | [+1.76, +2.88] | 0.0001 | 0.0009 | yes |
| Kalman / PCP-MV | +2.85 | [+2.08, +3.87] | 0.0001 | 0.0009 | yes |
| Fast-Poly / CP | +1.69 | [+1.14, +2.34] | 0.0001 | 0.0009 | yes |
| Released greedy / CP | +1.56 | [+0.79, +2.12] | 0.0001 | 0.0009 | yes |
| Kalman / CP | +0.87 | [-0.16, +1.69] | 0.1114 | 0.3342 | no |
| 3DMOTFormer / CP | +0.21 | [-0.08, +0.67] | 0.5098 | 1.0000 | no |
| Poly-MOT / CP | +1.63 | [+1.06, +2.31] | 0.0001 | 0.0009 | yes |
| MCTrack / CP | +2.31 | [+1.39, +2.76] | 0.0001 | 0.0009 | yes |
| SimpleTrack / CP | +0.27 | [-0.03, +0.67] | 0.6134 | 1.0000 | no |

## own predicted boxes (vs no own boxes or vs all six frames) (11 tests)

| Comparison | Delta | 95% CI | p | p (Holm) | Holm sig. |
|---|---|---|---|---|---|
| KF_PRED - KF / PCP-MV | -0.54 | [-1.62, -0.01] | 0.0454 | 0.2724 | no |
| KF_PRED - KF / CP | -1.12 | [-2.07, -0.34] | 0.0050 | 0.0400 | yes |
| gamma 0.01, all - KF | +0.12 | [-0.88, +0.80] | 0.9200 | 1.0000 | no |
| gamma 0.5, interior (hindsight) - KF | +0.55 | [+0.05, +1.08] | 0.0294 | 0.2058 | no |
| gamma 0.01, interior (hindsight) - KF | +0.61 | [-0.03, +1.18] | 0.0650 | 0.3250 | no |
| H1 - KF | +0.51 | [-0.08, +1.01] | 0.0990 | 0.3960 | no |
| H2 - KF | +0.48 | [-0.30, +0.96] | 0.3174 | 0.9522 | no |
| H3 - KF | +0.08 | [-0.72, +0.63] | 0.8566 | 1.0000 | no |
| H1 - KF_PRED | +1.05 | [+0.66, +1.89] | 0.0001 | 0.0011 | yes |
| H2 - KF_PRED | +1.02 | [+0.66, +1.59] | 0.0001 | 0.0011 | yes |
| H3 - KF_PRED | +0.61 | [+0.39, +1.10] | 0.0001 | 0.0011 | yes |

## rule linker (I1) (8 tests)

| Comparison | Delta | 95% CI | p | p (Holm) | Holm sig. |
|---|---|---|---|---|---|
| Kalman / PCP-MV | +0.14 | [-0.08, +0.25] | 0.9808 | 1.0000 | no |
| Released greedy / CP | +0.12 | [-0.36, +0.74] | 0.4984 | 1.0000 | no |
| Kalman / CP | -0.23 | [-0.35, -0.16] | 0.0001 | 0.0008 | yes |
| Fast-Poly / CP | +0.27 | [-0.07, +0.36] | 0.3366 | 1.0000 | no |
| 3DMOTFormer / CP | +0.43 | [+0.02, +1.02] | 0.0414 | 0.2484 | no |
| Poly-MOT / CP | +0.00 | [-0.07, +0.14] | 0.9100 | 1.0000 | no |
| MCTrack / CP | -0.05 | [-0.15, +0.14] | 0.7746 | 1.0000 | no |
| SimpleTrack / CP | +1.42 | [+0.65, +2.01] | 0.0002 | 0.0014 | yes |

## linker x interpolation interaction (6 tests)

| Comparison | Delta | 95% CI | p | p (Holm) | Holm sig. |
|---|---|---|---|---|---|
| Kalman / PCP-MV, rule linker | +0.13 | [-0.31, +0.24] | 0.9382 | 1.0000 | no |
| Released greedy / CenterPoint, rule linker | +0.00 | [-0.52, +0.41] | 0.8426 | 1.0000 | no |
| Kalman / CenterPoint, rule linker | -0.20 | [-0.32, -0.14] | 0.0001 | 0.0006 | yes |
| Fast-Poly / CenterPoint, rule linker | +0.24 | [-0.21, +0.32] | 0.7526 | 1.0000 | no |
| 3DMOTFormer / CenterPoint, rule linker | +0.28 | [-0.10, +0.59] | 0.1628 | 0.6512 | no |
| Released greedy / PCP-MV, learned linker (tau 0.2) | +0.87 | [+0.01, +1.22] | 0.0456 | 0.2280 | no |

