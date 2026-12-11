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
[ -f "$T/IEEEtran.cls" ] || curl -sfL -o "$T/IEEEtran.cls" https://mirrors.ctan.org/macros/latex/contrib/IEEEtran/IEEEtran.cls
[ -f "$T/IEEEtran.bst" ] || curl -sfL -o "$T/IEEEtran.bst" https://mirrors.ctan.org/macros/latex/contrib/IEEEtran/bibtex/IEEEtran.bst
(cd "$T" && pdflatex -interaction=nonstopmode main >/dev/null && bibtex main >/dev/null && pdflatex -interaction=nonstopmode main >/dev/null \
  && pdflatex -interaction=nonstopmode main | grep -E "^!|Output written") || { echo "paper does not compile; see $T/main.log"; exit 1; }
rm -rf "$T"
cd "$OL"; git pull -q --rebase 2>&1 | sed 's/olp_[A-Za-z0-9_]*/olp_***/g'
mkdir -p deca_r_tracking_report
rm -rf deca_r_tracking_report/paper && cp -r "$REPO/paper" deca_r_tracking_report/paper && rm -rf deca_r_tracking_report/paper/__pycache__
cp "$REPO/report/report.tex" "$REPO/report/progress.tex" deca_r_tracking_report/
git add deca_r_tracking_report
if git diff --cached --quiet; then echo "Overleaf already up to date"; exit 0; fi
git -c user.name=PFUN4 -c user.email=funtech4444@gmail.com commit -qm "$MSG"
git push -q 2>&1 | sed 's/olp_[A-Za-z0-9_]*/olp_***/g' | grep -v "Updating references" || true
git log --oneline -1
