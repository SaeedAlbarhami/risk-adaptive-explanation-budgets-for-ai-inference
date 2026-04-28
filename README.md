# Risk-Adaptive Explanation Budgets for AI Inference

CENG709 Spring 2026 — Group 8 (UAEU). M/G/1 priority-queue simulation comparing fixed and adaptive SHAP-budget policies on the WDBC dataset.

## Quick Start

```bash
pip install -r requirements.txt
jupyter notebook CENG709_SP26_PRJ_G08_FinalProject.ipynb
```

Run all cells. First run collects data; for later runs flip the mode flags in the notebook to `"reuse"`:

- `DATA_MODE = "collect"` → `"reuse"`
- `READINESS_MODE = "run"` → `"reuse"`
- `PRODUCTION_MODE = "run"` → `"reuse"`

Regenerate the HTML/PDF report:

```bash
./export_report.sh
```

Reset all generated data:

```bash
python clean.py
```
