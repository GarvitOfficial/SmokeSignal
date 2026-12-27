#!/usr/bin/env bash
# Reproduce every number and figure in the repository.
set -euo pipefail
cd "$(dirname "$0")"
python3 -m pip install --quiet -r requirements.txt
python3 run_all.py
echo
echo "Headline numbers (fold A = tested winter 2025/26, fold B = tested winter 2024/25):"
python3 - <<'PY'
import json
d = json.load(open("results/metrics.json"))
for k in ("A", "B"):
    f = d["folds"][k]
    print(f"  fold {k}: RMSE(log)={f['model']['rmse_log']:.4f}  "
          f"Brier={f['model']['brier']:.4f}  AUC={f['auc']:.4f}  "
          f"coverage80={f['coverage80']:.4f}  value@C/L=0.2={f['at_base_ratio']['value']:.4f}")
PY
