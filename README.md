## Overview

This project simulates a medical AI prediction and explanation service as an M/G/1 priority queue. It compares fixed and adaptive budget allocation policies using empirical service-time data from KernelSHAP on the WDBC dataset.

## Files

| File | Purpose |
|---|---|
| `config.yaml` | All project, simulation, and policy configuration |
| `raeba_utils.py` | Core library: data collection, calibration, simulation (SimPy), verification, validation, production sweep |
| `CENG709_SP26_PRJ_G08_1_to_3_milestones.ipynb` | Main report notebook (Milestones 1-4) |
| `requirements.txt` | Python dependencies |
| `clean.py` | Delete all generated data files |

## Quick Start

```bash
pip install -r requirements.txt
```

Open the notebook and run all cells with:
- `DATA_MODE = "collect"` (first run) or `"reuse"` (subsequent runs)
- `READINESS_MODE = "run"` or `"reuse"`
- `PRODUCTION_MODE = "run"` or `"reuse"`

## Configuration (config.yaml)

| Section | Key settings |
|---|---|
| `project` | `budgets: [10, 50, 100]`, `n_reps: 30`, `aopc_steps: [1, 5, 10, 15]` |
| `simulation` | `simulation_horizon_seconds: 500`, `simulation_warmup_seconds: 100`, `load_factors_rho: [0.3, 0.6, 0.9]` |
| `policies` | Fixed 10, Fixed 50, Fixed 100, Adaptive (threshold-based routing) |

## Policies

| Policy | Description |
|---|---|
| `pol1_fixed_10` | Fixed budget 10 for all requests |
| `pol2_fixed_50` | Fixed budget 50 (reference baseline) |
| `pol3_fixed_100` | Fixed budget 100 |
| `pol4_threshold` | Adaptive: budget based on risk score zones |

Adaptive routing zones:
- θ < 0.40 → Confident benign → b=10
- 0.40 ≤ θ < 0.50 → Uncertain (leaning benign) → b=100
- 0.50 ≤ θ ≤ 0.60 → Uncertain (leaning malignant) → b=100
- θ > 0.60 → Confident malignant → b=50

## Generated Data

| File | Content |
|---|---|
| `data/processed/sample_manifest.csv` | 569 WDBC samples, 30 features |
| `data/processed/risk_score_empirical.csv` | Out-of-fold cancer-risk scores |
| `data/raw/baseline_raw.csv` | Prediction-only service times (b=0) |
| `data/raw/shap_raw.csv` | Prediction + explanation service times and AOPC fidelity |
| `data/processed/policy_results.csv` | Readiness check results |
| `data/processed/production_results.csv` | Production sweep results (100 seeds × 4 policies × 3 loads) |

## Service Time Measurement

Service time for b>0 includes prediction + KernelSHAP explanation. AOPC fidelity is computed offline after timing. Baseline (b=0) measures prediction only.
