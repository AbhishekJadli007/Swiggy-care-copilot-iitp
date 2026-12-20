#!/usr/bin/env bash
# Regenerate every data file, model and report, in order. Run from the repository root.
set -euo pipefail


export KMP_DUPLICATE_LIB_OK="${KMP_DUPLICATE_LIB_OK:-TRUE}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

python src/generate_data.py            # data/raw/ (seed 2604)
python scripts/report_part_a.py        # Part A: orders_clean.csv, orders_features.csv, data_audit.md, eda_findings.md
python -m src.train                    # Part B: segments, models v1/v2, modelling_report.md, model_registry.md (~4 min)
python -m src.text                     # Part C: ticket classifiers, text_report.md
python scripts/report_part_d.py        # Part D: policy stores, rag_report.md
python scripts/report_part_e.py        # Part E: agent_report.md
python scripts/report_part_f.py        # Part F: starts the API on 127.0.0.1:8000, api_log.md, risk_scores.csv
python -m pytest -q                    # acceptance checks
