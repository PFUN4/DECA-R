#!/bin/bash
# Regenerates every figure and table of the paper from results/*/summary.json, checks that the paper compiles,
# then copies paper/ and report/ to the supervisor's Overleaf (folder deca_r_tracking_report/ only) and pushes.
# Usage: bash paper/update_overleaf.sh "commit message"
set -eo pipefail
REPO=$(cd "$(dirname "$0")/.." && pwd); OL=${OVERLEAF_DIR:-/home/local/data/friday/overleaf_shared}
PY=${PY:-/home/local/data/friday/envs/pcp-mv/bin/python}
MSG=${1:-"Update paper figures, tables and text"}
$PY "$REPO/paper/make_figures.py"
# compile check in a scratch copy (IEEEtran.cls is provided by Overleaf; fetched here only for the check)
T=$(mktemp -d); cp -r "$REPO/paper/." "$T/"
IEEE=${IEEE_DIR:-/home/local/data/friday/tools/ieeetran}   # local copy of IEEEtran.cls/.bst from CTAN
cp "$IEEE"/IEEEtran.cls "$IEEE"/IEEEtran.bst "$T/" || { echo "IEEEtran.cls/.bst not found in $IEEE"; exit 1; }
(cd "$T" && pdflatex -interaction=nonstopmode main >/dev/null && bibtex main >/dev/null && pdflatex -interaction=nonstopmode main >/dev/null \
  && pdflatex -interaction=nonstopmode main | grep -E "^!|Output written") || { echo "paper does not compile; see $T/main.log"; exit 1; }
cp "$T/main.pdf" "$REPO/paper/main_preview.pdf"
# progress update: compile a preview too (lmodern is not installed locally; Overleaf uses it)
mkdir -p "$T/report" && sed '/lmodern/d' "$REPO/report/progress.tex" > "$T/report/progress.tex"
(cd "$T/report" && pdflatex -interaction=nonstopmode progress >/dev/null && pdflatex -interaction=nonstopmode progress | grep -E "^!|Output written") \
  || { echo "progress.tex does not compile; see $T/report/progress.log"; exit 1; }
cp "$T/report/progress.pdf" "$REPO/report/progress_preview.pdf"
# project explainer: compiled in the Overleaf layout (explainer next to paper/)
mkdir -p "$T/ex" && cp "$REPO/report/project_explainer.tex" "$T/ex/" && cp -r "$REPO/paper" "$T/ex/paper"
(cd "$T/ex" && pdflatex -interaction=nonstopmode project_explainer >/dev/null && bibtex project_explainer >/dev/null \
  && pdflatex -interaction=nonstopmode project_explainer >/dev/null && pdflatex -interaction=nonstopmode project_explainer | grep -E "^!|Output written") \
  || { echo "project_explainer.tex does not compile; see $T/ex/project_explainer.log"; exit 1; }
cp "$T/ex/project_explainer.pdf" "$REPO/report/project_explainer_preview.pdf"
# weekly supervisor updates (report/weekly_update_*.tex): same layout, compile check each
for W in "$REPO"/report/weekly_update_*.tex; do n=$(basename "$W" .tex); sed '/lmodern/d' "$W" > "$T/ex/$n.tex"
  (cd "$T/ex" && pdflatex -interaction=nonstopmode "$n" >/dev/null && { ! grep -q bibdata "$n.aux" || bibtex "$n" >/dev/null; } && pdflatex -interaction=nonstopmode "$n" >/dev/null && pdflatex -interaction=nonstopmode "$n" | grep -E "^!|Output written") \
    || { echo "$n.tex does not compile; see $T/ex/$n.log"; exit 1; }
  cp "$T/ex/$n.pdf" "$REPO/report/${n}_preview.pdf"; done
rm -rf "$T"
cd "$OL"; git pull -q --rebase 2>&1 | sed 's/olp_[A-Za-z0-9_]*/olp_***/g'
mkdir -p deca_r_tracking_report
rm -rf deca_r_tracking_report/paper && cp -r "$REPO/paper" deca_r_tracking_report/paper && rm -rf deca_r_tracking_report/paper/__pycache__
cp "$REPO/report/report.tex" "$REPO/report/progress.tex" "$REPO/report/progress_preview.pdf" "$REPO/report/method_directions.tex" "$REPO/report/method_directions.pdf" "$REPO/report/project_explainer.tex" deca_r_tracking_report/
cp "$REPO"/report/weekly_update_*.tex deca_r_tracking_report/
git add deca_r_tracking_report
if git diff --cached --quiet; then echo "Overleaf already up to date"; exit 0; fi
git -c user.name=PFUN4 -c user.email=funtech4444@gmail.com commit -qm "$MSG"
git push -q 2>&1 | sed 's/olp_[A-Za-z0-9_]*/olp_***/g' | grep -v "Updating references" || true
git log --oneline -1
