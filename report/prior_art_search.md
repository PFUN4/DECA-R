# Prior-art search: is evaluator gap-filling isolated anywhere? (15 Dec 2026)

Claim being checked: no prior paper isolates the nuScenes evaluator's interpolation of predicted tracks on frozen
submissions (interpolation on vs off, same boxes) and measures its effect across trackers.

| Date | Engine | Query | Relevant hits |
|---|---|---|---|
| 15 Dec 2026 | web (extended) | nuScenes tracking evaluation interpolation of predicted tracks effect on AMOTA | devkit tracking README (states the interpolation); SimpleTrack |
| 15 Dec 2026 | web (extended) | AMOTA evaluation artifact gap filling interpolation 3D multi-object tracking benchmark analysis | SimpleTrack; AB3DMOT (metric origin) |
| 15 Dec 2026 | web (standard) | nuscenes-devkit interpolate_tracks issue tracking metric bias predictions interpolated | devkit issue #1008 (read in full via the GitHub API: about max-recall reporting, no interpolation) |
| 15 Dec 2026 | web (standard) | rethinking AMOTA metric nuScenes tracking score averaging track confidence evaluation flaw | SimpleTrack; ByteTrackV2; GNN-PMB (none isolate interpolation) |
| 15 Dec 2026 | web (extended) | 3D MOT nuScenes "interpolation" evaluation protocol unfair comparison trackers AMOTA inflated 2025 2026 arXiv | SimpleTrack; InterTrack, AutoSelect (shared detections only) |

Earlier: the 23-paper uploaded set (CAST, Beyond Leaderboard Scores, Offline-Poly, OptiPMB and others) was read in full
(NOTES.md, literature check).

Finding: the closest prior work is
- SimpleTrack (ECCVW 2022): describes interpolation and score averaging; reports AMOTA 66.7 -> 68.7 from emitting motion
  predictions at 0.01x score; does not evaluate with interpolation off.
- Dimitrievski et al. (IEEE SENSORS 2022): disable score averaging and interpolation together; two trackers reverse
  order (0.637 vs 0.623 officially, 0.562 vs 0.637 without both); the separate effect of each step is not reported.
- Devkit issue #1141 (credited): the weight mirroring.
No source found isolates interpolation on frozen submissions across trackers with paired intervals. Limit: web
search only, English; no Scholar/Semantic Scholar API pass. The paper claims only what it does ("We isolate ..."),
with no "first" claim, which is the safe wording.
