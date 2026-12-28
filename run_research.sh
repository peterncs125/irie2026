#!/usr/bin/env bash
# Research Exploration: rebuild the numbers of the report's tables from the archived per-query scores.
# Needs only Python 3 (standard library); no GPU, no data download. Takes seconds.
# Regenerating the rewrites and scores themselves is described in docs/rewrite_reproduction.md.
#   bash run_research.sh
set -euo pipefail
cd "$(dirname "$0")"
python3 scripts/report_rows.py --root runs/20261226_research --out runs/research_report_rows.tex
python3 runs/20261226_research/timing/summary.py
echo "Table rows written to runs/research_report_rows.tex"
