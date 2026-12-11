# Paper draft (IEEE RA-L format)

- `main.tex`: the paper, IEEEtran journal format (RA-L). `references.bib`: bibliography (verify entries before submission).
- `make_figures.py`: builds every data figure (`figures/*.pdf`) and table (`tables/*.tex`) from `results/*/summary.json`.
  Never edit those by hand: rerun the script after any result changes.
- `update_overleaf.sh "message"`: rebuilds figures and tables, checks that the paper compiles, and pushes `paper/` and
  `report/` to the supervisor's Overleaf (folder `deca_r_tracking_report/` only).

Figure style: IEEE column width 3.5 in (two-column 7.16 in), 8 pt serif text, at most two validated colours per panel
(blue `#257de0`, orange `#f47230`), every series also direct-labelled or marker-coded.
