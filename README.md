# Risk-Adaptive Explanation Budgets for AI Inference

CENG709 Spring 2026 — Group 8 (UAEU). M/G/1 priority-queue simulation comparing fixed and adaptive SHAP-budget policies on the WDBC dataset.

## Repository Layout

```
.
├── CENG709_SP26_PRJ_G08_FinalProject.ipynb   Main report notebook
├── raeba_utils.py                            Core library (data, calibration, SimPy sim, sweeps)
├── requirements.txt                          Python dependencies
├── assets/
│   ├── config.yaml                           Project, simulation, and policy configuration
│   ├── export_report.sh                      Notebook → hide-input HTML → PDF exporter
│   ├── clean.py                              Reset all generated data
│   ├── flowchart_hd.png                      System-architecture flowchart used in the report
│   └── CIT_Logo.jpg                          UAEU CIT logo
├── data/
│   ├── raw/                                  Measured prediction and SHAP service times
│   ├── processed/                            Risk scores, policy and production sweep results
│   ├── calibration/                          Fitted service-time and AOPC models
│   └── figures/                              Generated PNG figures
└── report/                                   Final HTML, PDF, and presentation deliverables
```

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
./assets/export_report.sh
```

Reset all generated data:

```bash
python assets/clean.py
```
