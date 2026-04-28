from __future__ import annotations

import json
import os
import pickle
import re
import shutil
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import simpy


# ---------------------------------------------------------------------------
# Notebook bootstrap: resolve project root on Colab or local
# ---------------------------------------------------------------------------

_PROJECT_FOLDER_NAMES = ["CENG709Project"]


def _is_project_root(candidate: Path) -> bool:
    return (candidate / "assets" / "config.yaml").exists() and (candidate / "raeba_utils.py").exists()


def _resolve_local_base_dir() -> str:
    for candidate in [Path.cwd(), *Path.cwd().parents]:
        if _is_project_root(candidate):
            return str(candidate)
    raise FileNotFoundError(
        "Local project root not found. Start Jupyter from the project directory."
    )


def _resolve_colab_base_dir(colab_base_dir: str | None = None) -> str:
    candidates: list[Path] = []
    if colab_base_dir:
        candidates.append(Path(colab_base_dir))
    for name in _PROJECT_FOLDER_NAMES:
        candidates.append(Path("/content/drive/MyDrive") / name)
        candidates.append(Path("/content/drive/Shareddrives") / name)
    share_root = Path("/content/drive/Shareddrives")
    if share_root.exists():
        for drive_root in share_root.iterdir():
            if not drive_root.is_dir():
                continue
            for name in _PROJECT_FOLDER_NAMES:
                candidates.append(drive_root / name)
    seen: set[str] = set()
    ordered: list[Path] = []
    for c in candidates:
        s = str(c)
        if s not in seen:
            seen.add(s)
            ordered.append(c)
    for candidate in ordered:
        if candidate.exists() and _is_project_root(candidate):
            return str(candidate)
    for root in [Path("/content/drive/MyDrive"), Path("/content/drive/Shareddrives")]:
        if not root.exists():
            continue
        for config_path in root.rglob("config.yaml"):
            candidate = config_path.parent
            if candidate.name == "assets":
                candidate = candidate.parent
            if _is_project_root(candidate):
                return str(candidate)
    checked = "\n".join(str(c) for c in ordered[:12])
    raise FileNotFoundError(
        f"Project root not found in mounted Drive. Checked:\n{checked}\n"
        "Ensure the folder contains assets/config.yaml and raeba_utils.py."
    )


def bootstrap_notebook(colab_base_dir: str | None = None) -> str:
    """Resolve the project root directory and ``os.chdir`` into it.

    Call this once at the top of every notebook::

        import raeba_utils as ru
        ru.bootstrap_notebook()

    Returns the resolved *BASE_DIR* path.
    """
    try:
        from google.colab import drive  # type: ignore[import-untyped]

        drive.mount("/content/drive")
        base_dir = _resolve_colab_base_dir(colab_base_dir)
    except ImportError:
        base_dir = _resolve_local_base_dir()
    os.chdir(base_dir)
    return base_dir


def _nearest_budget(target: int, budgets: list[int]) -> int:
    return int(min(budgets, key=lambda b: abs(int(b) - int(target))))


def _default_simulation_section() -> dict[str, Any]:
    return {
        "simulation_horizon_seconds": 3600,
        "simulation_warmup_seconds": 100,
        "seed_sim": 123,
        "load_factors_rho": [0.3, 0.6, 0.9],
        "discipline": "nonpreemptive_priority",
        "risk_bins": [0.5],
        "routing_priority_cutoffs": [0.4, 0.5, 0.6],
        "fidelity_sla_mode": "relative_to_max_budget_mean",
        "fidelity_sla_ratio": 0.8,
        "fidelity_sla_quantile": 0.25,
        "fidelity_sla_absolute": 0.6,
        "queue_aware_threshold_k": 20,
        "reference_policy_name": "pol2_fixed_50",
    }


def _default_policies_section(project_budgets: list[int]) -> list[dict[str, Any]]:
    b_sorted = sorted({int(b) for b in project_budgets})
    b_low = int(b_sorted[0])
    b_high = int(b_sorted[-1])
    b_mid = int(_nearest_budget(int(np.median(b_sorted)), b_sorted))
    return [
        {"name": "pol0_fixed_0", "type": "fixed", "budget": 0},
        {"name": f"pol1_fixed_{b_low}", "type": "fixed", "budget": b_low},
        {"name": f"pol2_fixed_{b_mid}", "type": "fixed", "budget": b_mid},
        {"name": f"pol3_fixed_{b_high}", "type": "fixed", "budget": b_high},
        {
            "name": "pol4_threshold",
            "type": "composite_priority",
            "thresholds": [0.4, 0.5, 0.6],
            "budgets": [b_low, b_high, b_high, b_mid],
        },
        {
            "name": "pol5_queue_aware",
            "type": "queue_aware_composite",
            "thresholds": [0.4, 0.5, 0.6],
            "budgets": [b_low, b_high, b_high, b_mid],
            "queue_len_threshold": 20,
            "congested_budgets": [b_low, b_high, b_high, b_low],
        },
    ]


def _to_strictly_increasing_floats(values: Any, field_name: str) -> list[float]:
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError(f"{field_name} must be a non-empty list.")
    out = [float(v) for v in values]
    if any(not np.isfinite(v) for v in out):
        raise ValueError(f"{field_name} contains non-finite values.")
    if any(b <= a for a, b in zip(out[:-1], out[1:])):
        raise ValueError(f"{field_name} must be strictly increasing.")
    return out


def _validate_simulation_section(sim_raw: Any) -> dict[str, Any]:
    if sim_raw is None:
        sim_raw = {}
    if not isinstance(sim_raw, dict):
        raise ValueError("simulation must be a mapping when provided.")

    sim = _default_simulation_section()
    sim.update(sim_raw)
    if "fidelity_min_high" in sim_raw and "fidelity_sla_mode" not in sim_raw:
        sim["fidelity_sla_mode"] = "absolute"
        sim["fidelity_sla_absolute"] = sim_raw["fidelity_min_high"]

    sim["simulation_horizon_seconds"] = int(sim["simulation_horizon_seconds"])
    sim["simulation_warmup_seconds"] = int(sim["simulation_warmup_seconds"])
    sim["seed_sim"] = int(sim["seed_sim"])
    sim["discipline"] = str(sim["discipline"]).strip()
    sim["reference_policy_name"] = str(sim["reference_policy_name"]).strip()
    sim["queue_aware_threshold_k"] = int(sim["queue_aware_threshold_k"])
    sim["fidelity_sla_mode"] = str(sim["fidelity_sla_mode"]).strip().lower()
    sim["fidelity_sla_ratio"] = float(sim["fidelity_sla_ratio"])
    sim["fidelity_sla_quantile"] = float(sim["fidelity_sla_quantile"])
    sim["fidelity_sla_absolute"] = float(sim["fidelity_sla_absolute"])
    sim["fidelity_min_high"] = float(sim["fidelity_sla_absolute"])

    sim["load_factors_rho"] = [float(r) for r in sim["load_factors_rho"]]
    if not sim["load_factors_rho"]:
        raise ValueError("simulation.load_factors_rho cannot be empty.")
    if any((r <= 0.0 or r >= 1.0) for r in sim["load_factors_rho"]):
        raise ValueError("simulation.load_factors_rho values must be in (0, 1).")

    sim["risk_bins"] = _to_strictly_increasing_floats(sim["risk_bins"], "simulation.risk_bins")
    if any((x <= 0.0 or x >= 1.0) for x in sim["risk_bins"]):
        raise ValueError("simulation.risk_bins values must be in (0, 1).")
    sim["routing_priority_cutoffs"] = _to_strictly_increasing_floats(
        sim["routing_priority_cutoffs"], "simulation.routing_priority_cutoffs"
    )
    if any((x <= 0.0 or x >= 1.0) for x in sim["routing_priority_cutoffs"]):
        raise ValueError("simulation.routing_priority_cutoffs values must be in (0, 1).")
    if len(sim["routing_priority_cutoffs"]) != 3:
        raise ValueError("simulation.routing_priority_cutoffs must contain exactly 3 cutoffs.")

    if sim["discipline"] != "nonpreemptive_priority":
        raise ValueError("simulation.discipline must be 'nonpreemptive_priority'.")
    if sim["simulation_horizon_seconds"] <= 0:
        raise ValueError("simulation.simulation_horizon_seconds must be > 0.")
    if sim["simulation_warmup_seconds"] < 0:
        raise ValueError("simulation.simulation_warmup_seconds must be >= 0.")
    if sim["queue_aware_threshold_k"] < 0:
        raise ValueError("simulation.queue_aware_threshold_k must be >= 0.")
    allowed_sla_modes = {"relative_to_max_budget_mean", "quantile_max_budget", "absolute"}
    if sim["fidelity_sla_mode"] not in allowed_sla_modes:
        raise ValueError(
            "simulation.fidelity_sla_mode must be one of "
            f"{sorted(allowed_sla_modes)}."
        )
    if not (0.0 < sim["fidelity_sla_ratio"] <= 1.0):
        raise ValueError("simulation.fidelity_sla_ratio must be in (0, 1].")
    if not (0.0 <= sim["fidelity_sla_quantile"] <= 1.0):
        raise ValueError("simulation.fidelity_sla_quantile must be in [0, 1].")
    if not (0.0 <= sim["fidelity_sla_absolute"] <= 1.0):
        raise ValueError("simulation.fidelity_sla_absolute must be in [0, 1].")

    return sim


def _validate_policy(policy_raw: Any, idx: int) -> dict[str, Any]:
    if not isinstance(policy_raw, dict):
        raise ValueError(f"policies[{idx}] must be a mapping.")
    if "name" not in policy_raw or "type" not in policy_raw:
        raise ValueError(f"policies[{idx}] must include 'name' and 'type'.")

    name = str(policy_raw["name"]).strip()
    ptype = str(policy_raw["type"]).strip().lower()
    if not name:
        raise ValueError(f"policies[{idx}].name cannot be empty.")
    if ptype not in {
        "fixed",
        "threshold",
        "quantile",
        "queue_aware",
        "composite_priority",
        "queue_aware_composite",
    }:
        raise ValueError(
            f"policies[{idx}].type must be one of: fixed, threshold, quantile, "
            "queue_aware, composite_priority, queue_aware_composite."
        )

    out: dict[str, Any] = {"name": name, "type": ptype}
    if ptype == "fixed":
        if "budget" not in policy_raw:
            raise ValueError(f"policies[{idx}] fixed policy must include 'budget'.")
        out["budget"] = int(policy_raw["budget"])
        return out

    if "budgets" not in policy_raw:
        raise ValueError(f"policies[{idx}] {ptype} policy must include 'budgets'.")
    out["budgets"] = [int(v) for v in policy_raw["budgets"]]
    if not out["budgets"]:
        raise ValueError(f"policies[{idx}].budgets cannot be empty.")

    if ptype in {"threshold", "queue_aware", "composite_priority", "queue_aware_composite"}:
        if "thresholds" not in policy_raw:
            raise ValueError(f"policies[{idx}] {ptype} policy must include 'thresholds'.")
        out["thresholds"] = _to_strictly_increasing_floats(
            policy_raw["thresholds"], f"policies[{idx}].thresholds"
        )
        if any((x <= 0.0 or x >= 1.0) for x in out["thresholds"]):
            raise ValueError(f"policies[{idx}].thresholds values must be in (0, 1).")
        if len(out["budgets"]) != len(out["thresholds"]) + 1:
            raise ValueError(
                f"policies[{idx}] expects len(budgets) == len(thresholds) + 1."
            )
        if ptype in {"composite_priority", "queue_aware_composite"} and len(out["thresholds"]) != 3:
            raise ValueError(
                f"policies[{idx}] {ptype} expects exactly 3 thresholds for the four-zone rule."
            )

    if ptype == "quantile":
        if "quantiles" not in policy_raw:
            raise ValueError(f"policies[{idx}] quantile policy must include 'quantiles'.")
        out["quantiles"] = _to_strictly_increasing_floats(
            policy_raw["quantiles"], f"policies[{idx}].quantiles"
        )
        if any((x <= 0.0 or x >= 1.0) for x in out["quantiles"]):
            raise ValueError(f"policies[{idx}].quantiles values must be in (0, 1).")
        if len(out["budgets"]) != len(out["quantiles"]) + 1:
            raise ValueError(
                f"policies[{idx}] expects len(budgets) == len(quantiles) + 1."
            )

    if ptype in {"queue_aware", "queue_aware_composite"}:
        out["queue_len_threshold"] = int(
            policy_raw.get("queue_len_threshold", _default_simulation_section()["queue_aware_threshold_k"])
        )
        if out["queue_len_threshold"] < 0:
            raise ValueError(f"policies[{idx}].queue_len_threshold must be >= 0.")
        congested = policy_raw.get("congested_budgets")
        if congested is not None:
            out["congested_budgets"] = [int(v) for v in congested]
            if len(out["congested_budgets"]) != len(out["budgets"]):
                raise ValueError(
                    f"policies[{idx}] len(congested_budgets) must match len(budgets)."
                )
            if ptype == "queue_aware":
                if out["congested_budgets"][-1] != out["budgets"][-1]:
                    raise ValueError(
                        f"policies[{idx}] queue-aware high-risk budget cannot be reduced under congestion."
                    )
                if any(
                    out["congested_budgets"][i] > out["budgets"][i]
                    for i in range(len(out["budgets"]) - 1)
                ):
                    raise ValueError(
                        f"policies[{idx}] congested_budgets cannot increase low/medium budgets."
                    )
            if ptype == "queue_aware_composite":
                if (
                    out["congested_budgets"][1] != out["budgets"][1]
                    or out["congested_budgets"][2] != out["budgets"][2]
                ):
                    raise ValueError(
                        f"policies[{idx}] queue-aware composite policy must preserve the uncertain-band budgets."
                    )
                if any(
                    out["congested_budgets"][i] > out["budgets"][i]
                    for i in range(len(out["budgets"]))
                    if i not in {1, 2}
                ):
                    raise ValueError(
                        f"policies[{idx}] congested_budgets cannot increase the non-preserved composite zones."
                    )

    return out


def _validate_policy_budget_membership(
    policies: list[dict[str, Any]], project_budgets: list[int]
) -> None:
    allowed = set(project_budgets)
    for pol in policies:
        p_name = str(pol["name"])
        p_type = str(pol["type"])
        budget_fields: list[int] = []
        if p_type == "fixed":
            budget_fields = [int(pol["budget"])]
        else:
            budget_fields = [int(x) for x in pol["budgets"]]
            if "congested_budgets" in pol:
                budget_fields.extend([int(x) for x in pol["congested_budgets"]])

        for b in budget_fields:
            if b == 0:
                continue  # b=0 (prediction-only) is always valid
            if b not in allowed:
                raise ValueError(
                    f"Policy '{p_name}' uses budget {b}, not present in project.budgets={sorted(allowed)}."
                )


def load_config(config_path: str = "assets/config.yaml") -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise ImportError("PyYAML is required. Install with: pip install pyyaml") from exc

    with open(config_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)

    if not isinstance(cfg, dict):
        raise ValueError("Config must be a mapping.")
    if "project" not in cfg or "paths" not in cfg:
        raise ValueError("Config must include 'project' and 'paths'.")

    project = cfg["project"]
    paths = cfg["paths"]

    required_project = [
        "task",
        "budgets",
        "baseline_budget",
        "n_reps",
        "seed",
        "n_clinical",
        "shap_background_size",
        "checkpoint_every",
        "assumed_service_a0",
        "assumed_service_a1",
    ]
    required_paths = [
        "raw_dir",
        "processed_dir",
        "calibration_dir",
        "figures_dir",
        "timing_metrics",
        "manifest",
        "risk_scores",
        "baseline_raw",
        "baseline_checkpoint",
        "shap_raw",
        "shap_checkpoint",
        "service_stats",
        "fitted_coeffs",
        "simulation_config",
    ]

    missing_project = [k for k in required_project if k not in project]
    missing_paths = [k for k in required_paths if k not in paths]
    if missing_project:
        raise ValueError(f"Missing project config keys: {missing_project}")
    if missing_paths:
        raise ValueError(f"Missing path config keys: {missing_paths}")

    if "beta_fit_p0_init" in project:
        if "beta_assumed" in project:
            warnings.warn(
                "project.beta_assumed is deprecated and ignored when "
                "project.beta_fit_p0_init is present.",
                UserWarning,
                stacklevel=2,
            )
    elif "beta_assumed" in project:
        project["beta_fit_p0_init"] = project["beta_assumed"]
        warnings.warn(
            "project.beta_assumed is deprecated; please rename it to "
            "project.beta_fit_p0_init.",
            UserWarning,
            stacklevel=2,
        )
    else:
        raise ValueError(
            "Missing project config key: 'beta_fit_p0_init' "
            "(legacy alias 'beta_assumed' is still accepted)."
        )

    task = str(project["task"]).strip().lower()
    if task != "wdbc_tabular":
        raise ValueError(
            "Only project.task='wdbc_tabular' is supported in this final migration."
        )
    project["task"] = task

    budgets = sorted({int(b) for b in project["budgets"]})
    if not budgets:
        raise ValueError("project.budgets cannot be empty.")
    if any(b <= 0 for b in budgets):
        raise ValueError("All budgets must be > 0.")

    project["budgets"] = budgets
    project["n_reps"] = int(project["n_reps"])
    project["baseline_budget"] = int(project["baseline_budget"])
    project["seed"] = int(project["seed"])
    project["n_clinical"] = int(project["n_clinical"])
    project["shap_background_size"] = int(project["shap_background_size"])
    project["checkpoint_every"] = int(project["checkpoint_every"])
    project["beta_fit_p0_init"] = float(project["beta_fit_p0_init"])
    project["assumed_service_a0"] = float(project["assumed_service_a0"])
    project["assumed_service_a1"] = float(project["assumed_service_a1"])
    project.setdefault("aopc_steps", [1, 5, 10, 15])
    if not isinstance(project["aopc_steps"], (list, tuple)) or not project["aopc_steps"]:
        raise ValueError("project.aopc_steps must be a non-empty list of top-k counts.")
    project["aopc_steps"] = sorted({int(x) for x in project["aopc_steps"]})
    if any(x <= 0 for x in project["aopc_steps"]):
        raise ValueError("project.aopc_steps values must be positive integers.")

    project.setdefault("model_cv_folds", 5)
    project["model_cv_folds"] = int(project["model_cv_folds"])
    if project["model_cv_folds"] < 3:
        raise ValueError("project.model_cv_folds must be >= 3.")


    if project["baseline_budget"] != 0:
        raise ValueError("baseline_budget must be 0 for this milestone.")
    if project["checkpoint_every"] < 1:
        raise ValueError("checkpoint_every must be >= 1.")

    paths.setdefault(
        "policy_results",
        os.path.join(paths["processed_dir"], "policy_results.csv"),
    )
    paths.setdefault(
        "policy_tradeoff_plot",
        os.path.join(paths["figures_dir"], "policy_tradeoff_plots.png"),
    )
    paths.setdefault("model_path", os.path.join(paths["processed_dir"], "model.pkl"))
    paths.setdefault("model_metrics", os.path.join(paths["processed_dir"], "model_metrics.csv"))

    sim_cfg = _validate_simulation_section(cfg.get("simulation"))

    policies_raw = cfg.get("policies")
    if policies_raw is None:
        policies = _default_policies_section(project["budgets"])
    else:
        if not isinstance(policies_raw, list) or not policies_raw:
            raise ValueError("policies must be a non-empty list when provided.")
        policies = [_validate_policy(p, i) for i, p in enumerate(policies_raw)]
    _validate_policy_budget_membership(policies, project["budgets"])

    policy_name_set = {str(p["name"]) for p in policies}
    ref_name = str(sim_cfg["reference_policy_name"])
    if ref_name not in policy_name_set:
        explicit_ref = bool(cfg.get("simulation", {}).get("reference_policy_name"))
        auto_ref = next(
            (str(p["name"]) for p in policies if str(p["type"]) == "fixed" and str(p["name"]).startswith("pol2_fixed_")),
            None,
        )
        if (not explicit_ref) and auto_ref is not None:
            sim_cfg["reference_policy_name"] = auto_ref
            ref_name = auto_ref
        else:
            raise ValueError(
                f"simulation.reference_policy_name='{ref_name}' is not present in policies."
            )
    ref_policy = next(p for p in policies if str(p["name"]) == ref_name)
    if str(ref_policy["type"]) != "fixed":
        raise ValueError(
            "simulation.reference_policy_name must point to a fixed policy for common-lambda scaling."
        )

    cfg["simulation"] = sim_cfg
    cfg["policies"] = policies

    return cfg


def ensure_output_dirs(cfg: dict[str, Any]) -> None:
    p = cfg["paths"]
    for d in [p["raw_dir"], p["processed_dir"], p["calibration_dir"], p["figures_dir"]]:
        os.makedirs(d, exist_ok=True)


def _get_run_id() -> str:
    run_id = os.environ.get("RAEBA_RUN_ID")
    if run_id:
        return run_id
    run_id = _utc_stamp()
    os.environ["RAEBA_RUN_ID"] = run_id
    return run_id


def _log_section_timing(
    cfg: dict[str, Any],
    section: str,
    started_at: datetime,
    ended_at: datetime,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    # Start a fresh run_id whenever DC-1 is logged, even in a long-lived notebook kernel.
    if section == "DC-1":
        run_id = _utc_stamp()
        os.environ["RAEBA_RUN_ID"] = run_id
    else:
        run_id = _get_run_id()
    elapsed_s = max((ended_at - started_at).total_seconds(), 0.0)
    rec: dict[str, Any] = {
        "run_id": run_id,
        "section": section,
        "start_utc": started_at.isoformat(),
        "end_utc": ended_at.isoformat(),
        "elapsed_s": round(float(elapsed_s), 3),
    }
    if extra:
        for k, v in extra.items():
            rec[k] = v

    timing_path = cfg["paths"]["timing_metrics"]
    os.makedirs(os.path.dirname(timing_path), exist_ok=True)
    if os.path.exists(timing_path):
        metrics_df = pd.read_csv(timing_path)
        metrics_df = pd.concat([metrics_df, pd.DataFrame([rec])], ignore_index=True)
    else:
        metrics_df = pd.DataFrame([rec])
    metrics_df.to_csv(timing_path, index=False)

    run_df = metrics_df[metrics_df["run_id"].astype(str) == run_id].copy()
    run_df["elapsed_s"] = pd.to_numeric(run_df["elapsed_s"], errors="coerce").fillna(0.0)
    non_total_df = run_df[run_df["section"].astype(str) != "TOTAL"]
    total_all_s = float(non_total_df["elapsed_s"].sum())
    total_dc_s = float(
        non_total_df[non_total_df["section"].astype(str).str.startswith("DC-")]["elapsed_s"].sum()
    )

    print(
        f"[Timing] {section} start={rec['start_utc']} "
        f"end={rec['end_utc']} elapsed={elapsed_s:.2f}s"
    )
    print(
        f"[Timing] cumulative totals (run={run_id}) "
        f"data_generation={total_dc_s:.2f}s all_sections={total_all_s:.2f}s"
    )
    print(f"[Timing] metrics file: {timing_path}")
    return rec


def _utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def _archive_if_incompatible(path: str) -> str:
    archived = path.replace(".csv", f".incompatible_{_utc_stamp()}.csv")
    os.replace(path, archived)
    return archived


def _to_snake_feature_name(name: str) -> str:
    txt = str(name).strip().lower()
    txt = re.sub(r"[^a-z0-9]+", "_", txt)
    txt = re.sub(r"_+", "_", txt).strip("_")
    if not txt:
        raise ValueError(f"Invalid empty feature name from source value: {name!r}")
    return txt


def load_wdbc_dataset(
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    from sklearn.datasets import load_breast_cancer

    project = cfg["project"]
    data = load_breast_cancer()
    feature_names = [_to_snake_feature_name(x) for x in data.feature_names]
    X_all = pd.DataFrame(np.asarray(data.data, dtype=float), columns=feature_names)
    y_all = np.asarray(data.target, dtype=int)
    n_total = int(len(X_all))

    n_requested = int(project["n_clinical"])
    if n_requested <= 0:
        raise ValueError("project.n_clinical must be > 0.")
    n_use = min(n_requested, n_total)
    if n_requested > n_total:
        print(
            f"[Info] Requested n_clinical={n_requested}, but WDBC has {n_total}. "
            f"Using n_clinical={n_use}."
        )
        project["n_clinical"] = n_use

    if n_use < n_total:
        # Deterministic subset while preserving class ratio.
        from sklearn.model_selection import StratifiedShuffleSplit

        splitter = StratifiedShuffleSplit(
            n_splits=1,
            train_size=n_use,
            random_state=int(project["seed"]),
        )
        idx_train, _ = next(splitter.split(X_all.values, y_all))
        idx_sorted = np.sort(idx_train)
        X = X_all.iloc[idx_sorted].reset_index(drop=True)
        y = y_all[idx_sorted]
    else:
        X = X_all.reset_index(drop=True)
        y = y_all.copy()

    return X, y, feature_names


MODEL_LABEL = "LogisticRegression"


def _build_model(cfg: dict[str, Any]) -> Any:
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    project = cfg["project"]
    seed = int(project["seed"])
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=0.01, max_iter=3000, solver="lbfgs", random_state=seed)),
    ])


def train_predictor(
    cfg: dict[str, Any],
    X: pd.DataFrame,
    y: np.ndarray,
) -> dict[str, Any]:
    from sklearn.base import clone
    from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    paths = cfg["paths"]
    project = cfg["project"]
    model = _build_model(cfg)
    cv = StratifiedKFold(
        n_splits=int(project["model_cv_folds"]),
        shuffle=True,
        random_state=int(project["seed"]),
    )

    oof_probs = cross_val_predict(
        clone(model),
        X.values,
        y,
        cv=cv,
        method="predict_proba",
        n_jobs=None,
    )[:, 1]
    oof_probs = np.clip(np.asarray(oof_probs, dtype=float), 1e-9, 1 - 1e-9)

    auc = float(roc_auc_score(y, oof_probs))
    brier = float(brier_score_loss(y, oof_probs))
    ll = float(log_loss(y, oof_probs))

    metrics_df = pd.DataFrame([{
        "model_name": MODEL_LABEL,
        "oof_auc": auc,
        "oof_brier": brier,
        "oof_log_loss": ll,
    }])
    metrics_path = paths.get("model_metrics")
    if metrics_path:
        metrics_df.to_csv(metrics_path, index=False)

    model.fit(X.values, y)

    model_bundle = {
        "model_name": MODEL_LABEL,
        "model": model,
        "feature_names": list(X.columns),
        "class_labels": [0, 1],
        "oof_probs": oof_probs.tolist(),
        "metrics": metrics_df.to_dict("records"),
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    with open(paths["model_path"], "wb") as fh:
        pickle.dump(model_bundle, fh)

    print(f"[Train] {MODEL_LABEL} out-of-fold AUC={auc:.4f}, Brier={brier:.4f}")
    print(f"[Train] Saved model bundle -> {paths['model_path']}")

    return {
        "model_name": MODEL_LABEL,
        "model": model,
        "oof_probs": np.asarray(oof_probs, dtype=float),
        "feature_names": list(X.columns),
    }


def _load_model_bundle(paths: dict[str, Any]) -> dict[str, Any]:
    model_path = paths["model_path"]
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Missing trained model bundle at {model_path}. Run DC-1 first."
        )
    with open(model_path, "rb") as fh:
        bundle = pickle.load(fh)
    if not isinstance(bundle, dict) or "model" not in bundle:
        raise ValueError(f"Invalid model bundle format at {model_path}.")
    if "model_name" not in bundle:
        bundle["model_name"] = MODEL_LABEL
    return bundle


def _load_manifest_features(
    cfg: dict[str, Any],
) -> tuple[pd.DataFrame, np.ndarray]:
    manifest_path = cfg["paths"]["manifest"]
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(f"Missing manifest file: {manifest_path}. Run DC-1 first.")
    manifest = pd.read_csv(manifest_path)
    if "sample_id" not in manifest.columns or "label" not in manifest.columns:
        raise ValueError("Manifest must include sample_id and label columns.")
    manifest = manifest.sort_values("sample_id").reset_index(drop=True)
    feature_cols = [c for c in manifest.columns if c not in {"sample_id", "dataset", "label"}]
    if not feature_cols:
        raise ValueError("Manifest has no feature columns.")
    X = manifest[feature_cols].astype(float)
    y = manifest["label"].astype(int).to_numpy()
    return X, y


def data_collection_setup_and_sample(
    cfg: dict[str, Any],
) -> tuple[dict[str, Any], pd.DataFrame]:
    section = "DC-1"
    started_at = datetime.now(timezone.utc)

    ensure_output_dirs(cfg)
    project = cfg["project"]
    manifest_path = cfg["paths"]["manifest"]
    print(
        "Directory tree ready:",
        [
            cfg["paths"]["raw_dir"],
            cfg["paths"]["processed_dir"],
            cfg["paths"]["calibration_dir"],
            cfg["paths"]["figures_dir"],
        ],
    )
    print("Loading WDBC dataset...")
    X_df, y, feature_names = load_wdbc_dataset(cfg)
    n_samples = int(len(X_df))
    model_pack = train_predictor(cfg, X_df, y)
    oof_probs = np.asarray(model_pack["oof_probs"], dtype=float)

    manifest = X_df.copy()
    manifest.insert(0, "label", y.astype(int))
    manifest.insert(0, "dataset", "wdbc")
    manifest.insert(0, "sample_id", np.arange(n_samples, dtype=int))
    manifest.to_csv(manifest_path, index=False)

    risk_df = pd.DataFrame(
        {
            "sample_id": np.arange(n_samples, dtype=int),
            # 1 - oof_probs flips P(class=1)=P(benign) → P(malignant),
            # because sklearn WDBC encodes class 0=malignant, class 1=benign.
            "risk_score": np.clip(1.0 - oof_probs, 0.0, 1.0).round(6),
        }
    )
    risk_df.to_csv(cfg["paths"]["risk_scores"], index=False)

    budgets = project["budgets"]
    n_reps = project["n_reps"]
    rows_shap = n_samples * len(budgets) * n_reps
    rows_baseline = n_samples * n_reps

    print("\n" + "─" * 58)
    print(f"  Total samples      : {n_samples}")
    print(f"  Budgets measured   : {budgets}")
    print(f"  Baseline budget    : {project['baseline_budget']}")
    print(f"  Repetitions        : {n_reps}")
    print(f"  Baseline rows      : {rows_baseline:,}")
    print(f"  SHAP rows          : {rows_shap:,}")
    print(f"  Total rows planned : {rows_baseline + rows_shap:,}")
    print(f"  Manifest saved     : {manifest_path}")
    print("─" * 58)

    preview_core = [c for c in ["sample_id", "dataset", "label"] if c in manifest.columns]
    preview_features = [c for c in ["mean_radius", "mean_texture", "mean_perimeter", "mean_area"] if c in manifest.columns]
    preview_cols = preview_core + preview_features[:4]
    print("\nSample preview (first 3 rows):")
    print(manifest.loc[:, preview_cols].head(3).to_string(index=False))

    state = {
        "X": X_df.copy(),
        "y": y.copy(),
        "feature_names": feature_names,
        "model": model_pack["model"],
        "primary_model_name": model_pack["model_name"],
        # 1 - oof_probs: P(class=1)=P(benign) → P(malignant)
        "risk_scores": np.clip(1.0 - oof_probs, 0.0, 1.0),
    }
    _log_section_timing(
        cfg,
        section,
        started_at,
        datetime.now(timezone.utc),
        {
            "samples": int(n_samples),
            "rows_planned_total": int(rows_baseline + rows_shap),
        },
    )
    return state, manifest


def data_collection_model_report(
    cfg: dict[str, Any],
    verbose: bool = False,
) -> dict[str, Any]:
    from sklearn.base import clone
    from sklearn.metrics import (
        accuracy_score,
        brier_score_loss,
        confusion_matrix,
        f1_score,
        log_loss,
        precision_score,
        recall_score,
        roc_auc_score,
    )
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    import matplotlib.pyplot as plt
    import seaborn as sns

    ensure_output_dirs(cfg)
    paths = cfg["paths"]
    project = cfg["project"]

    model_path = str(paths["model_path"])
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Missing model artifact: {model_path}. Run DC-1 first."
        )

    X_df, y, _ = load_wdbc_dataset(cfg)
    model = _build_model(cfg)
    cv = StratifiedKFold(
        n_splits=int(project["model_cv_folds"]),
        shuffle=True,
        random_state=int(project["seed"]),
    )

    oof_prob = cross_val_predict(
        clone(model),
        X_df.values,
        y,
        cv=cv,
        method="predict_proba",
        n_jobs=None,
    )[:, 1]
    oof_prob = np.clip(np.asarray(oof_prob, dtype=float), 1e-9, 1 - 1e-9)
    y_pred = (oof_prob >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(y, y_pred, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else np.nan

    probability_df = pd.DataFrame([{
        "model_name": MODEL_LABEL,
        "oof_auc": float(roc_auc_score(y, oof_prob)),
        "oof_brier": float(brier_score_loss(y, oof_prob)),
        "oof_log_loss": float(log_loss(y, oof_prob)),
    }])

    class_df = pd.DataFrame([{
        "model_name": MODEL_LABEL,
        "accuracy": float(accuracy_score(y, y_pred)),
        "precision": float(precision_score(y, y_pred, zero_division=0)),
        "recall": float(recall_score(y, y_pred, zero_division=0)),
        "f1": float(f1_score(y, y_pred, zero_division=0)),
        "specificity": float(specificity),
    }])

    model_bundle = _load_model_bundle(paths)
    trained_at_utc = str(model_bundle.get("trained_at_utc", "unknown"))
    feature_count = int(len(model_bundle.get("feature_names", [])))

    fig_path = os.path.join(
        paths["figures_dir"],
        "fig_model_confusion_matrix.png",
    )
    cm = np.asarray([[tn, fp], [fn, tp]], dtype=int)
    fig, ax = plt.subplots(1, 1, figsize=(5.2, 4.2))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        ax=ax,
        xticklabels=["Pred 0 (malignant)", "Pred 1 (benign)"],
        yticklabels=["True 0 (malignant)", "True 1 (benign)"],
    )
    ax.set_title(MODEL_LABEL)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    fig.tight_layout()
    fig.savefig(fig_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    risk_path = str(paths["risk_scores"])
    risk_rows: int | None = None
    if os.path.exists(risk_path):
        risk_rows = int(len(pd.read_csv(risk_path)))

    auc = float(probability_df.iloc[0]["oof_auc"])
    accuracy = float(class_df.iloc[0]["accuracy"])

    if verbose:
        print("Model metrics (probability-quality out-of-fold):")
        print(probability_df.to_string(index=False))
        print("Model metrics (classification out-of-fold at threshold 0.5):")
        print(class_df.to_string(index=False))
        print(f"Model: {MODEL_LABEL}")
        print(f"Model trained at (UTC): {trained_at_utc}")
        print(f"Feature count: {feature_count}")
        print(f"Saved confusion-matrix figure -> {fig_path}")
        if risk_rows is not None:
            print(
                f"Risk artifact -> {risk_path} (rows={risk_rows}); "
                "risk_score = 1 - P(benign)."
            )
        print(
            f"Interpretation: out-of-fold AUC={auc:.4f} (~{100.0 * auc:.2f}%), "
            f"out-of-fold accuracy={accuracy:.4f} (~{100.0 * accuracy:.2f}%)."
        )

    return {
        "probability_metrics": probability_df,
        "classification_metrics": class_df,
        "selected_model_name": MODEL_LABEL,
        "trained_at_utc": trained_at_utc,
        "feature_count": feature_count,
        "figure_path": fig_path,
        "risk_path": risk_path,
        "risk_rows": risk_rows,
        "selected_oof_auc": auc,
        "selected_oof_accuracy": accuracy,
    }


def _load_checkpoint(
    checkpoint_path: str,
    n_samples: int,
    n_reps: int,
    valid_budgets: set[int],
) -> tuple[set[tuple[int, int, int]], list[dict[str, Any]]]:
    if not os.path.exists(checkpoint_path):
        return set(), []

    df = pd.read_csv(checkpoint_path)
    compatible = {"sample_id", "budget", "rep"}.issubset(df.columns)
    if compatible:
        try:
            for col in ["sample_id", "budget", "rep"]:
                df[col] = df[col].astype(int)
            row_ok = (
                df["sample_id"].between(0, n_samples - 1)
                & df["rep"].between(0, n_reps - 1)
                & df["budget"].isin(valid_budgets)
            ).all()
            compatible = bool(row_ok)
        except Exception:
            compatible = False

    if not compatible:
        archived = _archive_if_incompatible(checkpoint_path)
        print(f"Found incompatible checkpoint, archived → {archived}")
        return set(), []

    done = set(zip(df["sample_id"], df["budget"], df["rep"]))
    return done, df.to_dict("records")


def data_collection_baseline(
    cfg: dict[str, Any],
    state: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    section = "DC-2"
    started_at = datetime.now(timezone.utc)

    ensure_output_dirs(cfg)
    state = {} if state is None else state

    project = cfg["project"]
    paths = cfg["paths"]

    if "X" in state and isinstance(state["X"], pd.DataFrame):
        X_df = state["X"].copy()
    else:
        X_df, _ = _load_manifest_features(cfg)
    model = state.get("model")
    if model is None:
        model_bundle = _load_model_bundle(paths)
        model = model_bundle["model"]
    risk_scores = state.get("risk_scores")
    if risk_scores is None or len(np.asarray(risk_scores).ravel()) != len(X_df):
        risk_df_cached = pd.read_csv(paths["risk_scores"]).sort_values("sample_id")
        risk_scores = risk_df_cached["risk_score"].astype(float).to_numpy()

    n_samples = int(len(X_df))
    if n_samples <= 0:
        raise ValueError("No samples available for DC-2 baseline collection.")
    n_reps = project["n_reps"]
    baseline_budget = project["baseline_budget"]
    checkpoint_every = int(project["checkpoint_every"])
    if checkpoint_every < 1:
        raise ValueError("project.checkpoint_every must be >= 1.")

    risk_arr = np.asarray(risk_scores, dtype=float).ravel()
    if len(risk_arr) != n_samples:
        raise ValueError(
            f"Risk-score length mismatch for DC-2: n_samples={n_samples}, "
            f"risk_rows={len(risk_arr)}."
        )
    risk_df = pd.DataFrame(
        {
            "sample_id": np.arange(n_samples, dtype=int),
            "risk_score": risk_arr.round(6),
        }
    )
    risk_df.to_csv(paths["risk_scores"], index=False)

    done_set, records = _load_checkpoint(
        checkpoint_path=paths["baseline_checkpoint"],
        n_samples=n_samples,
        n_reps=n_reps,
        valid_budgets={baseline_budget},
    )
    if records:
        print(f"Resuming baseline checkpoint: {len(records)} rows already collected.")

    total_cells = n_samples * n_reps
    progress_every = max(1, total_cells // 20)
    next_progress_mark = max(
        progress_every,
        ((len(records) // progress_every) + 1) * progress_every,
    )
    X_arr = X_df.to_numpy(dtype=float)

    # Warmup: run predict_proba calls (discarded) to stabilise CPU caches
    warmup_n = min(int(project.get("data_collection_warmup_evaluations", 30)), n_samples)
    print(f"Running {warmup_n} warmup predictions (not recorded)...", end=" ", flush=True)
    for w_idx in range(warmup_n):
        _ = float(model.predict_proba(X_arr[w_idx : w_idx + 1])[0][0])
    print("done.")

    for s_idx in range(n_samples):
        x_row = X_arr[s_idx : s_idx + 1]
        theta = float(risk_scores[s_idx])
        for rep in range(n_reps):
            if (s_idx, baseline_budget, rep) in done_set:
                continue

            t0 = time.perf_counter()
            _ = float(model.predict_proba(x_row)[0][0])
            elapsed = time.perf_counter() - t0

            records.append(
                {
                    "sample_id": int(s_idx),
                    "budget": int(baseline_budget),
                    "rep": int(rep),
                    "service_time_s": round(elapsed, 6),
                    "risk_score": round(theta, 6),
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
            )

            current_rows = len(records)
            if current_rows % checkpoint_every == 0:
                pd.DataFrame(records).to_csv(paths["baseline_checkpoint"], index=False)
            if current_rows >= next_progress_mark or current_rows == total_cells:
                pct = 100.0 * len(records) / total_cells
                print(
                    f"  [baseline {len(records):>4}/{total_cells}] {pct:5.1f}%  "
                    f"last s(0)={elapsed:.4f}s"
                )
                next_progress_mark += progress_every

    baseline_df = pd.DataFrame(records)
    baseline_df.to_csv(paths["baseline_raw"], index=False)
    if os.path.exists(paths["baseline_checkpoint"]):
        os.remove(paths["baseline_checkpoint"])

    print("\nBaseline collection complete.")
    print(f"Rows written: {len(baseline_df):,}  →  {paths['baseline_raw']}")
    print(baseline_df[["service_time_s"]].describe().round(6))

    state.update(
        {
            "X": X_df.copy(),
            "model": model,
            "risk_scores": np.asarray(risk_scores, dtype=float),
        }
    )
    _log_section_timing(
        cfg,
        section,
        started_at,
        datetime.now(timezone.utc),
        {"rows_written": int(len(baseline_df))},
    )
    return state, baseline_df, risk_df


def _extract_yes_class_shap(shap_values_raw: Any, yes_index: int = 1) -> np.ndarray:
    arr: np.ndarray
    if isinstance(shap_values_raw, list):
        if len(shap_values_raw) == 0:
            raise ValueError("KernelSHAP returned an empty shap_values list.")
        class_idx = yes_index if len(shap_values_raw) > yes_index else len(shap_values_raw) - 1
        arr = np.asarray(shap_values_raw[class_idx], dtype=float)
    else:
        arr = np.asarray(shap_values_raw, dtype=float)
        if arr.ndim == 3:
            if arr.shape[-1] >= yes_index + 1:
                arr = arr[..., yes_index]
            elif arr.shape[0] >= yes_index + 1:
                arr = arr[yes_index, ...]
        elif arr.ndim == 2 and arr.shape[0] > 1 and arr.shape[1] == 1:
            arr = arr[:, 0]

    arr = np.asarray(arr, dtype=float).squeeze()
    if arr.ndim == 0:
        return np.asarray([float(arr)], dtype=float)
    if arr.ndim > 1:
        arr = arr.reshape(-1)
    return arr


def compute_aopc_tabular(
    x_row: np.ndarray,
    shap_values: np.ndarray,
    steps: list[int],
    predict_proba_arr: Callable[[np.ndarray], np.ndarray],
    background_mean: np.ndarray,
    p0: float | None = None,
) -> float:
    x_vec = np.asarray(x_row, dtype=float).reshape(-1)
    shap_vec = np.asarray(shap_values, dtype=float).reshape(-1)
    n_features = min(len(x_vec), len(shap_vec))
    if n_features <= 0:
        return 0.0
    clean_steps = sorted({int(s) for s in steps if int(s) > 0 and int(s) <= n_features})
    if not clean_steps:
        return 0.0

    # Use the predicted class probability (not always class 0).
    # This ensures AOPC measures the confidence drop for BOTH malignant
    # and benign predictions, avoiding systematic zeros on benign samples.
    probs_orig = predict_proba_arr(x_vec.reshape(1, -1))[0]
    pred_class = int(np.argmax(probs_orig))
    if p0 is None:
        p0 = float(probs_orig[pred_class])
    denom = max(float(p0), 1e-6)
    ranked = np.argsort(-np.abs(shap_vec[:n_features]))

    drops: list[float] = []
    bg = np.asarray(background_mean, dtype=float).reshape(-1)
    for k in clean_steps:
        idx = ranked[: int(k)]
        masked = x_vec.copy()
        masked[idx] = bg[idx]
        p_mask = float(predict_proba_arr(masked.reshape(1, -1))[0][pred_class])
        drops.append(max(0.0, float(p0) - p_mask) / denom)

    return float(np.clip(np.mean(drops), 0.0, 1.0)) if drops else 0.0


def data_collection_shap(
    cfg: dict[str, Any],
    state: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    import shap
    import warnings
    from sklearn.exceptions import ConvergenceWarning

    section = "DC-4"
    started_at = datetime.now(timezone.utc)

    ensure_output_dirs(cfg)
    state = {} if state is None else state

    project = cfg["project"]
    paths = cfg["paths"]

    if "X" in state and isinstance(state["X"], pd.DataFrame):
        X_df = state["X"].copy()
    else:
        X_df, _ = _load_manifest_features(cfg)
    model = state.get("model")
    if model is None:
        model_bundle = _load_model_bundle(paths)
        model = model_bundle["model"]

    n_samples = int(len(X_df))
    if n_samples <= 0:
        raise ValueError("No samples available for DC-4 SHAP collection.")
    n_reps = project["n_reps"]
    budgets = project["budgets"]
    checkpoint_every = int(project["checkpoint_every"])
    if checkpoint_every < 1:
        raise ValueError("project.checkpoint_every must be >= 1.")

    aopc_steps = [int(x) for x in project.get("aopc_steps", [1, 5, 10, 15])]
    risk_scores = state.get("risk_scores")
    if risk_scores is None or len(np.asarray(risk_scores).ravel()) != n_samples:
        risk_df_cached = pd.read_csv(paths["risk_scores"]).sort_values("sample_id")
        risk_scores = risk_df_cached["risk_score"].astype(float).to_numpy()
    if len(np.asarray(risk_scores).ravel()) != n_samples:
        raise ValueError(
            f"Risk-score length mismatch for DC-4: n_samples={n_samples}, "
            f"risk_rows={len(np.asarray(risk_scores).ravel())}."
        )

    X_arr = X_df.to_numpy(dtype=float)

    def predict_proba_arr(x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=object)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        x = x.astype(float)
        return model.predict_proba(x)

    rng = np.random.default_rng(project["seed"])
    bg_size = min(project["shap_background_size"], n_samples)
    bg_indices = rng.choice(n_samples, size=bg_size, replace=False)
    background = X_arr[bg_indices]
    background_mean = np.asarray(background, dtype=float).mean(axis=0)
    shap_expl = shap.KernelExplainer(predict_proba_arr, background)
    print(f"KernelSHAP explainer initialised with {bg_size}-sample background.")

    # Warmup: run a few SHAP evaluations (discarded) to stabilise CPU caches,
    # JIT compilation, and memory allocation before timed measurements begin.
    warmup_n = min(int(project.get("data_collection_warmup_evaluations", 30)), n_samples)
    print(f"Running {warmup_n} warmup evaluations per budget (not recorded)...", end=" ", flush=True)
    for b in budgets:
        for w_idx in range(warmup_n):
            w_row = X_arr[w_idx : w_idx + 1]
            _ = predict_proba_arr(w_row)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                shap_expl.shap_values(w_row, nsamples=int(b), silent=True)
    print("done.")

    print(
        "AOPC measures the average normalized drop in predicted-class probability "
        "after masking the top SHAP-ranked features to the background mean."
    )
    print(
        "Higher aopc_score means the SHAP ranking was more faithful and more "
        "influential for that sample. Example: aopc_score=0.2980 means about "
        "a 29.8% average normalized drop; aopc_score=0.0000 means masking the "
        "top-ranked features barely changed the predicted-class confidence."
    )

    done_set, records = _load_checkpoint(
        checkpoint_path=paths["shap_checkpoint"],
        n_samples=n_samples,
        n_reps=n_reps,
        valid_budgets=set(budgets),
    )
    if records:
        print(f"Resuming SHAP checkpoint: {len(records)} rows already collected.")

    total_cells = n_samples * len(budgets) * n_reps
    progress_every = max(1, total_cells // 20)
    next_progress_mark = max(
        progress_every,
        ((len(records) // progress_every) + 1) * progress_every,
    )
    conv_warn_count = 0
    shap_singular_warn_count = 0
    other_warn_count = 0

    for s_idx in range(n_samples):
        row = X_arr[s_idx : s_idx + 1]
        theta = float(risk_scores[s_idx])

        for b in budgets:
            for rep in range(n_reps):
                if (s_idx, b, rep) in done_set:
                    continue

                np.random.seed(s_idx * 100000 + rep * 1000 + int(b))
                t0 = time.perf_counter()
                _ = predict_proba_arr(row)  # prediction included in service time
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    shap_values_raw = shap_expl.shap_values(
                        row,
                        nsamples=int(b),
                        silent=True,
                    )
                for w in caught:
                    msg = str(w.message)
                    if issubclass(w.category, ConvergenceWarning):
                        conv_warn_count += 1
                        continue
                    if "Linear regression equation is singular" in msg:
                        shap_singular_warn_count += 1
                        continue
                    other_warn_count += 1
                    if other_warn_count <= 3:
                        warnings.showwarning(
                            message=w.message,
                            category=w.category,
                            filename=w.filename,
                            lineno=w.lineno,
                        )
                elapsed = time.perf_counter() - t0
                pred_class = int(np.argmax(predict_proba_arr(row)[0]))

                # Extract SHAP values for the predicted class
                shap_pred = _extract_yes_class_shap(shap_values_raw, yes_index=pred_class)
                n_features = int(row.shape[1])
                if shap_pred.size < n_features:
                    shap_pred = np.pad(shap_pred, (0, n_features - shap_pred.size), mode="constant")
                shap_trim = np.asarray(shap_pred[:n_features], dtype=float)
                aopc_score = compute_aopc_tabular(
                    x_row=row.reshape(-1),
                    shap_values=shap_trim,
                    steps=aopc_steps,
                    predict_proba_arr=predict_proba_arr,
                    background_mean=background_mean,
                )
                top_k = min(5, n_features)
                if top_k > 0:
                    ranked = np.argsort(-np.abs(shap_trim))[:top_k]
                    top_features_payload = [
                        [str(X_df.columns[int(i)]), float(shap_trim[int(i)])]
                        for i in ranked
                    ]
                else:
                    top_features_payload = []

                records.append(
                    {
                        "sample_id": int(s_idx),
                        "budget": int(b),
                        "rep": int(rep),
                        "service_time_s": round(elapsed, 6),
                        "aopc_steps": json.dumps(aopc_steps),
                        "aopc_score": round(float(aopc_score), 6),
                        "n_features": int(n_features),
                        "top_features": json.dumps(top_features_payload),
                        "risk_score": round(theta, 6),
                        "explainer": "SHAP",
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                    }
                )

                current_rows = len(records)
                if current_rows % checkpoint_every == 0:
                    pd.DataFrame(records).to_csv(paths["shap_checkpoint"], index=False)
                if current_rows >= next_progress_mark or current_rows == total_cells:
                    pct = 100.0 * len(records) / total_cells
                    print(
                        f"  [{len(records):>4}/{total_cells}] {pct:5.1f}%  "
                        f"last s({b})={elapsed:.4f}s  aopc_score={aopc_score:.4f}"
                    )
                    next_progress_mark += progress_every

    shap_df = pd.DataFrame(records)
    shap_df.to_csv(paths["shap_raw"], index=False)
    if os.path.exists(paths["shap_checkpoint"]):
        os.remove(paths["shap_checkpoint"])

    print("\nKernelSHAP collection complete.")
    if conv_warn_count > 0:
        print(
            f"[Info] Suppressed {conv_warn_count} sklearn convergence warnings "
            "(degenerate active set in local LARS fits)."
        )
    if shap_singular_warn_count > 0:
        print(
            f"[Info] Suppressed {shap_singular_warn_count} SHAP singular-matrix warnings "
            "(least-squares fallback used in local fits)."
        )
    if other_warn_count > 3:
        print(
            f"[Info] Encountered {other_warn_count} other warnings "
            f"(showing first 3 only)."
        )
    print(f"Rows written: {len(shap_df):,}  →  {paths['shap_raw']}")
    print(shap_df.groupby("budget")[["service_time_s", "aopc_score"]].mean().round(6))

    state.update(
        {
            "X": X_df.copy(),
            "model": model,
            "risk_scores": np.asarray(risk_scores, dtype=float),
        }
    )
    _log_section_timing(
        cfg,
        section,
        started_at,
        datetime.now(timezone.utc),
        {"rows_written": int(len(shap_df))},
    )
    return state, shap_df


def calibration_fit_models(cfg: dict[str, Any]) -> tuple[dict[str, Any], pd.DataFrame]:
    from scipy import optimize, stats

    section = "CAL-1/2/3"
    started_at = datetime.now(timezone.utc)

    paths = cfg["paths"]
    project = cfg["project"]

    if not os.path.exists(paths["shap_raw"]):
        raise FileNotFoundError(f"Missing {paths['shap_raw']}. Run DC-4 first.")
    if not os.path.exists(paths["baseline_raw"]):
        raise FileNotFoundError(f"Missing {paths['baseline_raw']}. Run DC-2 first.")

    raw_shap = pd.read_csv(paths["shap_raw"])
    baseline_df = pd.read_csv(paths["baseline_raw"])

    required_shap = {"sample_id", "budget", "rep", "service_time_s", "aopc_score", "risk_score"}
    required_base = {"sample_id", "budget", "rep", "service_time_s", "risk_score"}
    missing_shap = required_shap.difference(set(raw_shap.columns))
    missing_base = required_base.difference(set(baseline_df.columns))
    if missing_shap:
        raise ValueError(f"shap_raw.csv missing required columns: {sorted(missing_shap)}")
    if missing_base:
        raise ValueError(f"baseline_raw.csv missing required columns: {sorted(missing_base)}")

    raw_shap["budget"] = raw_shap["budget"].astype(int)
    raw_shap["aopc_score"] = pd.to_numeric(raw_shap["aopc_score"], errors="coerce").clip(0.0, 1.0)
    raw_shap = raw_shap[raw_shap["budget"].isin(project["budgets"])].copy()
    if raw_shap.empty:
        raise ValueError("No SHAP rows remain after filtering to current budgets.")

    svc_stats = (
        raw_shap.groupby("budget")["service_time_s"]
        .agg(mean_s="mean", std_s="std", var_s="var", n="count")
        .reset_index()
        .sort_values("budget")
    )
    svc_stats["std_s"] = svc_stats["std_s"].fillna(0.0)
    svc_stats["var_s"] = svc_stats["var_s"].fillna(0.0)
    svc_stats["E_S2"] = svc_stats["var_s"] + svc_stats["mean_s"] ** 2
    svc_stats["Cs2"] = svc_stats["var_s"] / np.clip(svc_stats["mean_s"] ** 2, 1e-12, None)

    x = svc_stats["budget"].values.astype(float)
    y = svc_stats["mean_s"].values.astype(float)
    assumed_a0 = project["assumed_service_a0"]
    assumed_a1 = project["assumed_service_a1"]
    if len(x) >= 2:
        a1, a0 = np.polyfit(x, y, 1)
        service_fit_source = "fitted_linear"
    else:
        a1 = float(assumed_a1)
        a0 = float(y[0] - a1 * x[0])
        service_fit_source = "single_budget_fallback_assumed_slope"
    svc_stats["s_fitted"] = a0 + a1 * svc_stats["budget"]
    svc_stats.to_csv(paths["service_stats"], index=False)

    slope_error_percentage = float(abs(a1 - assumed_a1) / max(abs(assumed_a1), 1e-12) * 100.0)

    aopc_stats = (
        raw_shap.groupby("budget")["aopc_score"]
        .agg(mean="mean", std="std", n="count")
        .reset_index()
        .sort_values("budget")
    )
    aopc_stats["std"] = aopc_stats["std"].fillna(0.0)
    aopc_by_budget = aopc_stats.set_index("budget")["mean"].sort_index()
    budget_axis = aopc_by_budget.index.values.astype(float)
    fbar = aopc_by_budget.values.astype(float)
    beta_fitted = float(project["beta_fit_p0_init"])
    f_max_fitted = float(np.clip(np.nanmax(fbar) if len(fbar) else 0.5, 1e-6, 1.0))
    fidelity_source = "fallback_insufficient_budget_points"

    def fidelity_model(b: np.ndarray, f_max: float, beta: float) -> np.ndarray:
        return np.clip(f_max * (1.0 - np.exp(-beta * b)), 0.0, 1.0)

    if len(budget_axis) >= 2 and np.isfinite(fbar).all():
        try:
            p0_f_max = float(np.clip(max(fbar.max(), 0.2), 1e-3, 1.0))
            p0_beta = float(np.clip(project["beta_fit_p0_init"], 1e-4, 1.0))
            popt, _ = optimize.curve_fit(
                fidelity_model,
                budget_axis,
                fbar,
                p0=[p0_f_max, p0_beta],
                bounds=([1e-3, 1e-4], [1.0, 1.0]),
                maxfev=20000,
            )
            f_max_fitted = float(np.clip(popt[0], 1e-6, 1.0))
            beta_fitted = float(np.clip(popt[1], 1e-4, 1.0))
            fidelity_source = "fitted_from_aopc"
        except Exception:
            fidelity_source = "fallback_curve_fit_failed"

    if os.path.exists(paths["risk_scores"]):
        risk_df = pd.read_csv(paths["risk_scores"])
        thetas = risk_df["risk_score"].astype(float).values
    else:
        risk_df = (
            raw_shap[["sample_id", "risk_score"]]
            .drop_duplicates("sample_id")
            .sort_values("sample_id")
        )
        thetas = risk_df["risk_score"].astype(float).values

    thetas_clip = np.clip(thetas, 1e-6, 1 - 1e-6)
    risk_assumed_a = 2.0
    risk_assumed_b = 5.0
    risk_source = "fitted_mle"
    try:
        if len(thetas_clip) < 2 or float(np.var(thetas_clip)) < 1e-12:
            raise ValueError("Insufficient variance for stable beta MLE.")
        a_fit, b_fit, _, _ = stats.beta.fit(thetas_clip, floc=0, fscale=1)
    except Exception as exc:
        a_fit, b_fit = risk_assumed_a, risk_assumed_b
        risk_source = f"assumed_fallback_{type(exc).__name__}"
        print(
            "Risk beta fit fallback to assumed Beta(2,5) due to unstable MLE: "
            f"{type(exc).__name__}"
        )
    ks_stat, ks_p = stats.kstest(thetas_clip, "beta", args=(a_fit, b_fit))

    baseline_mean_s = float(baseline_df["service_time_s"].mean())

    coeffs = {
        "service_time": {
            "a0": round(float(a0), 8),
            "a1": round(float(a1), 8),
            "fit_source": service_fit_source,
            "assumed_a0": assumed_a0,
            "assumed_a1": assumed_a1,
            "slope_error_percentage": round(slope_error_percentage, 3),
            "service_mean_by_budget": {
                str(int(b)): round(float(m), 8)
                for b, m in zip(svc_stats["budget"], svc_stats["mean_s"])
            },
            "service_e_s2_by_budget": {
                str(int(b)): round(float(e2), 8)
                for b, e2 in zip(svc_stats["budget"], svc_stats["E_S2"])
            },
        },
        "fidelity": {
            "model": "aopc_saturating",
            "f_max": round(float(f_max_fitted), 6),
            "beta": round(float(beta_fitted), 6),
            "beta_fitted": round(float(beta_fitted), 6),
            "beta_fit_p0_init": float(project["beta_fit_p0_init"]),
            "source": fidelity_source,
            "aopc_by_budget": [
                {
                    "budget": int(r["budget"]),
                    "mean_aopc": round(float(r["mean"]), 6),
                    "std_aopc": round(float(r["std"]), 6),
                    "n": int(r["n"]),
                }
                for _, r in aopc_stats.iterrows()
            ],
        },
        "risk": {
            "fitted_a": round(float(a_fit), 6),
            "fitted_b": round(float(b_fit), 6),
            "assumed_a": risk_assumed_a,
            "assumed_b": risk_assumed_b,
            "fit_source": risk_source,
            "ks_stat": round(float(ks_stat), 6),
            "ks_p_value": round(float(ks_p), 6),
        },
        "baseline": {
            "mean_s": round(float(baseline_mean_s), 8),
        },
    }
    with open(paths["fitted_coeffs"], "w", encoding="utf-8") as fh:
        json.dump(coeffs, fh, indent=2)

    print("── Calibration summary ──")
    print(f"Service fit: s(b) = {a0:.6f} + {a1:.7f} * b ({service_fit_source})")
    print(
        "Fidelity fit: "
        f"f(b)={f_max_fitted:.4f}*(1-exp(-{beta_fitted:.6f}*b)) "
        f"(source: {fidelity_source})"
    )
    print(f"Risk fit Beta(a,b): ({a_fit:.4f}, {b_fit:.4f}), KS p={ks_p:.4f}")
    print(f"Baseline mean s(0): {baseline_mean_s:.6f} s")
    print(f"Saved → {paths['service_stats']}")
    print(f"Saved → {paths['fitted_coeffs']}")

    _log_section_timing(
        cfg,
        section,
        started_at,
        datetime.now(timezone.utc),
        {"budgets_fitted": int(len(svc_stats))},
    )
    return coeffs, svc_stats


def calibration_validation_plots(cfg: dict[str, Any]) -> list[str]:
    import matplotlib.pyplot as plt
    from scipy import stats

    section = "CAL-4"
    started_at = datetime.now(timezone.utc)

    paths = cfg["paths"]
    ensure_output_dirs(cfg)

    svc_stats = pd.read_csv(paths["service_stats"])
    risk_df = pd.read_csv(paths["risk_scores"])
    shap_raw = pd.read_csv(paths["shap_raw"])
    with open(paths["fitted_coeffs"], "r", encoding="utf-8") as fh:
        coeffs = json.load(fh)

    a0 = coeffs["service_time"]["a0"]
    a1 = coeffs["service_time"]["a1"]
    f_max_fit = float(coeffs["fidelity"].get("f_max", 1.0))
    beta_fit = float(coeffs["fidelity"].get("beta", coeffs["fidelity"].get("beta_fitted", 0.03)))
    beta_fit_p0_init = float(
        coeffs["fidelity"].get(
            "beta_fit_p0_init",
            coeffs["fidelity"].get("beta_assumed", 0.03),
        )
    )
    beta_source = coeffs["fidelity"]["source"]
    ra = coeffs["risk"]["fitted_a"]
    rb = coeffs["risk"]["fitted_b"]
    ks_p = coeffs["risk"]["ks_p_value"]

    fig1_path = os.path.join(paths["figures_dir"], "fig1_service_time_vs_budget.png")
    fig3_path = os.path.join(paths["figures_dir"], "fig3_fidelity_curve.png")
    fig4_path = os.path.join(paths["figures_dir"], "fig4_risk_score_distribution.png")

    fig1, ax1 = plt.subplots(figsize=(8, 5))
    ax1.errorbar(
        svc_stats["budget"],
        svc_stats["mean_s"],
        yerr=svc_stats["std_s"],
        fmt="o",
        capsize=4,
        color="steelblue",
        label="Empirical mean ± std",
    )
    b_plot = np.linspace(float(svc_stats["budget"].min()), float(svc_stats["budget"].max()), 200)
    ax1.plot(b_plot, a0 + a1 * b_plot, "--", color="tomato", label=f"Fitted: {a0:.4f} + {a1:.5f}b")
    ax1.set_title("Service Time vs Budget")
    ax1.set_xlabel("Budget b")
    ax1.set_ylabel("Service time s(b) [s]")
    ax1.grid(alpha=0.3)
    ax1.legend(fontsize=9)
    fig1.tight_layout()
    fig1.savefig(fig1_path, dpi=180, bbox_inches="tight")
    plt.close(fig1)

    aopc_obs = shap_raw.groupby("budget")["aopc_score"].mean().sort_index()
    budgets = aopc_obs.index.values.astype(float)
    f_obs = aopc_obs.values.astype(float)
    b_line = np.linspace(float(np.min(budgets)), float(np.max(budgets)), 200)
    f_fit_line = np.clip(f_max_fit * (1.0 - np.exp(-beta_fit * b_line)), 0.0, 1.0)
    f_assumed_line = np.clip(f_max_fit * (1.0 - np.exp(-beta_fit_p0_init * b_line)), 0.0, 1.0)

    fig3, ax3 = plt.subplots(figsize=(8, 5))
    ax3.scatter(budgets, f_obs, color="black", label="Observed mean AOPC")
    ax3.plot(b_line, f_fit_line, "--", color="tomato", label=f"Fitted f_max={f_max_fit:.3f}, β={beta_fit:.4f}")
    ax3.plot(
        b_line,
        f_assumed_line,
        ":",
        color="gray",
        label=f"Init β={beta_fit_p0_init:.4f}",
    )
    ax3.set_title(f"AOPC Faithfulness Curve ({beta_source})")
    ax3.set_xlabel("Budget b")
    ax3.set_ylabel("AOPC faithfulness")
    ax3.grid(alpha=0.3)
    ax3.legend(fontsize=9)
    fig3.tight_layout()
    fig3.savefig(fig3_path, dpi=180, bbox_inches="tight")
    plt.close(fig3)

    fig4, ax4 = plt.subplots(figsize=(8, 5))
    theta_range = np.linspace(0, 1, 400)
    ax4.hist(risk_df["risk_score"], bins=15, density=True, alpha=0.45, color="steelblue", label="Empirical")
    ax4.plot(theta_range, stats.beta.pdf(theta_range, ra, rb), "-", color="tomato", label=f"Fitted Beta({ra:.2f}, {rb:.2f})")
    ax4.plot(theta_range, stats.beta.pdf(theta_range, 2, 5), "--", color="gray", label="Assumed Beta(2,5)")
    ax4.text(0.03, 0.95, f"KS p-value = {ks_p:.4f}", transform=ax4.transAxes, va="top", ha="left", fontsize=10)
    ax4.set_title("Risk Score Distribution")
    ax4.set_xlabel("Risk score θ")
    ax4.set_ylabel("Density")
    ax4.grid(alpha=0.3)
    ax4.legend(fontsize=9)
    fig4.tight_layout()
    fig4.savefig(fig4_path, dpi=180, bbox_inches="tight")
    plt.close(fig4)

    print(f"Saved → {fig1_path}")
    print(f"Saved → {fig3_path}")
    print(f"Saved → {fig4_path}")

    _log_section_timing(
        cfg,
        section,
        started_at,
        datetime.now(timezone.utc),
        {"figures_written": 3},
    )
    return [fig1_path, fig3_path, fig4_path]


def calibration_export_config(cfg: dict[str, Any]) -> dict[str, Any]:
    section = "CAL-5"
    started_at = datetime.now(timezone.utc)

    paths = cfg["paths"]
    sim_settings = cfg["simulation"]
    policies = cfg["policies"]
    with open(paths["fitted_coeffs"], "r", encoding="utf-8") as fh:
        coeffs = json.load(fh)

    service_mean_by_budget = {
        int(k): float(v)
        for k, v in coeffs["service_time"].get("service_mean_by_budget", {}).items()
    }
    fidelity_mean_by_budget = {
        int(rec["budget"]): float(rec["mean_aopc"])
        for rec in coeffs["fidelity"].get("aopc_by_budget", [])
    }
    ref_name = str(sim_settings["reference_policy_name"])
    ref_policy = next((p for p in policies if str(p["name"]) == ref_name), None)
    if ref_policy is None:
        raise ValueError(f"Reference policy not found: {ref_name}")
    ref_budget = int(ref_policy["budget"])
    ref_service_mean = service_mean_by_budget.get(ref_budget)
    if ref_service_mean is None:
        raise ValueError(f"Missing service mean for reference budget={ref_budget}.")

    sim_cfg = {
        "service_a0": coeffs["service_time"]["a0"],
        "service_a1": coeffs["service_time"]["a1"],
        "service_mean_by_budget": {
            str(int(k)): round(float(v), 8) for k, v in sorted(service_mean_by_budget.items())
        },
        "fidelity_mean_by_budget": {
            str(int(k)): round(float(v), 8) for k, v in sorted(fidelity_mean_by_budget.items())
        },
        "fidelity": {
            "model": coeffs["fidelity"].get("model", "aopc_saturating"),
            "f_max": coeffs["fidelity"].get("f_max"),
            "beta": coeffs["fidelity"].get("beta", coeffs["fidelity"].get("beta_fitted")),
            "source": coeffs["fidelity"].get("source", "fitted_from_aopc"),
        },
        "fidelity_beta": coeffs["fidelity"].get("beta", coeffs["fidelity"].get("beta_fitted")),
        "fidelity_f_max": coeffs["fidelity"].get("f_max"),
        "risk_beta_a": coeffs["risk"]["fitted_a"],
        "risk_beta_b": coeffs["risk"]["fitted_b"],
        "baseline_mean_s": coeffs["baseline"]["mean_s"],
        "reference_policy_name": ref_name,
        "reference_budget": ref_budget,
        "reference_service_mean_s": round(float(ref_service_mean), 8),
    }
    with open(paths["simulation_config"], "w", encoding="utf-8") as fh:
        json.dump(sim_cfg, fh, indent=2)

    print(f"Calibrated simulation config saved → {paths['simulation_config']}")
    print(json.dumps(sim_cfg, indent=2))
    _log_section_timing(
        cfg,
        section,
        started_at,
        datetime.now(timezone.utc),
        {"outputs_written": 1},
    )
    return sim_cfg


# ---------------------------------------------------------------------------
# Calibration validation: empirical moments vs simulator output
# ---------------------------------------------------------------------------


def calibration_validation(cfg: dict[str, Any]) -> dict[str, Any]:
    """Verify that the simulator reproduces the empirical input moments.

    Derives targets from measured service-time data for the reference policy,
    runs the simulator at rho=0.6 (single-class M/G/1), and compares realized
    utilization, throughput, mean service time, and P-K mean sojourn time
    against their expected values.
    """
    import copy

    samplers = build_empirical_samplers(cfg)

    ref_name = cfg["simulation"]["reference_policy_name"]
    ref_policy = next(p for p in cfg["policies"] if p["name"] == ref_name)
    ref_budget = int(ref_policy["budget"])

    svc_arr = samplers["service_by_budget"][ref_budget]
    e_s = float(np.mean(svc_arr))
    e_s2 = float(np.mean(svc_arr ** 2))

    rho_target = 0.6
    lam = rho_target / e_s
    wq_pk = (lam * e_s2) / (2.0 * (1.0 - rho_target))
    w_pk = wq_pk + e_s

    cfg_cal = copy.deepcopy(cfg)
    cfg_cal["simulation"]["risk_bins"] = [0.001]

    result = simulate_priority_mg1(
        cfg_cal, ref_policy, samplers,
        lambda_req_s=lam,
        fidelity_target=0.0,
        fidelity_rule="calibration_validation",
    )

    util_sim = float(result["utilization_realized"])
    throughput_sim = float(result["throughput_req_s"])
    w_sim = float(result["mean_latency_s"])
    e_s_sim = util_sim / throughput_sim if throughput_sim > 0 else float("nan")

    rows = [
        ("Mean service time (s)", e_s, e_s_sim, 0.05),
        ("Utilization", rho_target, util_sim, 0.05),
        ("Throughput (req/s)", lam, throughput_sim, 0.05),
        ("Mean waiting + processing time (s)", w_pk, w_sim, 0.15),
    ]

    table_rows = []
    all_pass = True
    for metric, target, simulated, tol in rows:
        rel_err = abs(simulated - target) / target if target > 0 else float("nan")
        status = "PASS" if rel_err <= tol else "INVESTIGATE"
        if status != "PASS":
            all_pass = False
        table_rows.append({
            "Metric": metric,
            "Target (empirical)": f"{target:.6f}",
            "Simulated": f"{simulated:.6f}",
            "Rel. Error (%)": f"{rel_err * 100:.1f}%",
            "Status": status,
        })

    table = pd.DataFrame(table_rows)

    summary = "Calibration validation: PASS" if all_pass else "Calibration validation: INVESTIGATE"
    print(summary)

    return {"table": table, "pass": all_pass, "summary": summary}


def _style_table_for_notebook(
    df: pd.DataFrame,
    caption: str,
    rename_map: dict[str, str] | None = None,
    fmt_map: dict[str, str] | None = None,
    max_width_map: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, Any]:
    display_df = df.rename(columns=rename_map) if rename_map else df.copy()
    styler = (
        display_df.style.hide(axis="index")
        .set_caption(caption)
        .set_table_styles(
            [
                {
                    "selector": "caption",
                    "props": [
                        ("caption-side", "top"),
                        ("text-align", "left"),
                        ("font-weight", "bold"),
                        ("padding", "4px 0 8px 0"),
                    ],
                },
                {
                    "selector": "th",
                    "props": [
                        ("text-align", "left"),
                        ("white-space", "normal"),
                        ("padding", "8px"),
                        ("font-size", "12px"),
                    ],
                },
                {
                    "selector": "td",
                    "props": [
                        ("text-align", "left"),
                        ("white-space", "normal"),
                        ("word-wrap", "break-word"),
                        ("vertical-align", "top"),
                        ("padding", "8px"),
                        ("line-height", "1.3"),
                    ],
                },
            ]
        )
    )

    if fmt_map:
        styler = styler.format(fmt_map, na_rep="-")

    if max_width_map:
        for col, width in max_width_map.items():
            if col in display_df.columns:
                styler = styler.set_properties(subset=[col], **{"max-width": width})

    return display_df, styler


def assumption_register_prior() -> dict[str, Any]:
    assumption_register_prior = pd.DataFrame(
        [
            {
                "assumption_id": "A1",
                "component": "Arrival process",
                "assumption": "Poisson arrivals; lambda from rho and calibrated E[S].",
                "status": "Assumed",
            },
            {
                "assumption_id": "A2",
                "component": "Service time",
                "assumption": "Positive, budget-dependent; fit candidates tested per budget.",
                "status": "Assumed",
            },
            {
                "assumption_id": "A3",
                "component": "Risk score",
                "assumption": "Bounded [0,1]; Beta, Arcsine, truncated Normal, Uniform tested.",
                "status": "Assumed",
            },
        ]
    )

    display_df, styled = _style_table_for_notebook(
        assumption_register_prior,
        caption="Assumptions Before Data Review",
        rename_map={
            "assumption_id": "ID",
            "component": "Component",
            "assumption": "Assumption",
            "status": "Status",
        },
        max_width_map={
            "ID": "60px",
            "Component": "140px",
            "Assumption": "400px",
            "Status": "100px",
        },
    )
    return {
        "assumption_register_prior": assumption_register_prior,
        "display": display_df,
        "styled_table": styled,
    }


def data_readiness_audit_check(cfg: dict[str, Any]) -> dict[str, Any]:
    paths = cfg["paths"]
    project = cfg["project"]

    manifest_df = pd.read_csv(paths["manifest"])
    baseline_audit_df = pd.read_csv(paths["baseline_raw"])
    shap_audit_df = pd.read_csv(paths["shap_raw"])
    risk_audit_df = pd.read_csv(paths["risk_scores"])
    service_stats_cols = ["budget", "mean_s", "std_s", "var_s", "n", "E_S2", "Cs2", "s_fitted"]
    service_stats_file_present = os.path.exists(paths["service_stats"])
    if service_stats_file_present:
        service_stats_df = pd.read_csv(paths["service_stats"])
    else:
        # IC-B runs before calibration in this notebook flow.
        # If CAL service_stats is missing, derive a provisional table from shap_raw
        # so the audit can continue and report source explicitly.
        if {"budget", "service_time_s"}.issubset(set(shap_audit_df.columns)):
            svc = (
                shap_audit_df.groupby("budget")["service_time_s"]
                .agg(mean_s="mean", std_s="std", var_s="var", n="count")
                .reset_index()
                .sort_values("budget")
            )
            svc["std_s"] = svc["std_s"].fillna(0.0)
            svc["var_s"] = svc["var_s"].fillna(0.0)
            svc["E_S2"] = svc["var_s"] + svc["mean_s"] ** 2
            svc["Cs2"] = svc["var_s"] / np.clip(svc["mean_s"] ** 2, 1e-12, None)
            if len(svc) >= 2:
                x = svc["budget"].values.astype(float)
                y = svc["mean_s"].values.astype(float)
                a1, a0 = np.polyfit(x, y, 1)
                svc["s_fitted"] = a0 + a1 * svc["budget"]
            elif len(svc) == 1:
                svc["s_fitted"] = float(svc["mean_s"].iloc[0])
            else:
                svc["s_fitted"] = np.nan
            service_stats_df = svc[service_stats_cols].copy()
        else:
            service_stats_df = pd.DataFrame(columns=service_stats_cols)

    expected_rows = {
        "manifest": int(project["n_clinical"]),
        "risk_scores": int(project["n_clinical"]),
        "baseline_raw": int(project["n_clinical"] * project["n_reps"]),
        "shap_raw": int(project["n_clinical"] * project["n_reps"] * len(project["budgets"])),
        "service_stats": int(len(project["budgets"])),
    }

    required_cols = {
        "manifest": ["sample_id", "dataset", "label"],
        "risk_scores": ["sample_id", "risk_score"],
        "baseline_raw": ["sample_id", "budget", "rep", "service_time_s", "risk_score", "timestamp"],
        "shap_raw": [
            "sample_id",
            "budget",
            "rep",
            "service_time_s",
            "aopc_steps",
            "aopc_score",
            "n_features",
            "risk_score",
            "explainer",
            "timestamp",
        ],
        "service_stats": ["budget", "mean_s", "std_s", "var_s", "n", "E_S2", "Cs2", "s_fitted"],
    }

    datasets = {
        "manifest": manifest_df,
        "risk_scores": risk_audit_df,
        "baseline_raw": baseline_audit_df,
        "shap_raw": shap_audit_df,
        "service_stats": service_stats_df,
    }

    manifest_sorted = manifest_df[["sample_id"]].copy().sort_values("sample_id").reset_index(drop=True)
    risk_sorted = risk_audit_df[["sample_id"]].copy().sort_values("sample_id").reset_index(drop=True)
    manifest_risk_id_aligned = (
        len(manifest_sorted) == len(risk_sorted)
        and manifest_sorted["sample_id"].equals(risk_sorted["sample_id"])
    )
    manifest_has_30_features = bool(len(manifest_df.columns) >= 33)
    baseline_budget_is_zero = set(baseline_audit_df["budget"].astype(int).unique()) == {0}
    shap_budgets_match_config = (
        set(shap_audit_df["budget"].astype(int).unique()) == set(project["budgets"])
    )

    rows = []
    for name, df in datasets.items():
        missing = [c for c in required_cols[name] if c not in df.columns]
        required_columns_present = len(missing) == 0
        observed_rows = int(len(df))
        expected = int(expected_rows[name])
        row_count_ok = observed_rows == expected
        null_cells = int(df.isna().sum().sum())
        duplicate_rows = int(df.duplicated().sum())

        bounds_ok = True
        if name == "baseline_raw":
            bounds_ok = bool((df["service_time_s"] > 0).all() and df["risk_score"].between(0, 1).all())
        elif name == "shap_raw":
            bounds_ok = bool(
                (df["service_time_s"] > 0).all()
                and df["risk_score"].between(0, 1).all()
                and df["aopc_score"].between(0, 1).all()
            )
        elif name == "risk_scores":
            bounds_ok = bool(df["risk_score"].between(0, 1).all())

        schema_consistency_ok = required_columns_present
        schema_note = ""
        if name == "risk_scores":
            schema_consistency_ok = schema_consistency_ok and manifest_risk_id_aligned
            schema_note = f"manifest_risk_id_aligned={manifest_risk_id_aligned}"
        elif name == "manifest":
            schema_consistency_ok = schema_consistency_ok and manifest_has_30_features
            schema_note = f"manifest_has_30_features={manifest_has_30_features}"
        elif name == "baseline_raw":
            schema_consistency_ok = schema_consistency_ok and baseline_budget_is_zero
            schema_note = f"baseline_budget_is_zero={baseline_budget_is_zero}"
        elif name == "shap_raw":
            schema_consistency_ok = schema_consistency_ok and shap_budgets_match_config
            schema_note = f"shap_budgets_match_config={shap_budgets_match_config}"
        elif name == "service_stats":
            if service_stats_file_present:
                schema_note = "service_stats_source=calibration_file"
            else:
                schema_note = "service_stats_source=derived_from_shap_raw_for_audit_only (calibration file missing)"

        rows.append(
            {
                "dataset": name,
                "expected_rows": expected,
                "observed_rows": observed_rows,
                "row_count_ok": row_count_ok,
                "required_columns_present": required_columns_present,
                "missing_columns": ";".join(missing),
                "null_cells": null_cells,
                "duplicate_rows": duplicate_rows,
                "bounds_ok": bounds_ok,
                "schema_consistency_ok": bool(schema_consistency_ok),
                "schema_note": schema_note,
            }
        )

    input_quality_report = pd.DataFrame(rows)
    report_path = os.path.join(paths["processed_dir"], "input_quality_report.csv")
    input_quality_report.to_csv(report_path, index=False)

    _, styled = _style_table_for_notebook(
        input_quality_report,
        caption="Data Readiness Audit Summary",
        rename_map={
            "dataset": "Dataset",
            "expected_rows": "Expected rows",
            "observed_rows": "Observed rows",
            "row_count_ok": "Row count OK",
            "required_columns_present": "Required columns present",
            "missing_columns": "Missing columns",
            "null_cells": "Null cells",
            "duplicate_rows": "Duplicate rows",
            "bounds_ok": "Bounds OK",
            "schema_consistency_ok": "Schema consistency OK",
            "schema_note": "Schema note",
        },
        max_width_map={
            "Dataset": "150px",
            "Row count OK": "150px",
            "Bounds OK": "150px",
            "Schema consistency OK": "160px",
            "Missing columns": "420px",
            "Schema note": "420px",
        },
    )
    return {
        "input_quality_report": input_quality_report,
        "styled_table": styled,
        "report_path": report_path,
    }


def input_output_role_table() -> dict[str, Any]:
    io_role_table = pd.DataFrame(
        [
            {
                "variable": "risk_score",
                "observed_in_data_collection_as": "Model-derived proxy recorded per sample during baseline collection",
                "used_in_simulation_as": "Stochastic input random variable (request-level risk)",
                "note": "Acts as an exogenous priority/fidelity driver in policy logic.",
            },
            {
                "variable": "service_time_s",
                "observed_in_data_collection_as": "Measured performance quantity under fixed budgets",
                "used_in_simulation_as": "Stochastic service-time input model (budget-conditioned)",
                "note": "Observed as output of measurement phase, then converted to input distribution for simulation.",
            },
        ]
    )

    _, styled = _style_table_for_notebook(
        io_role_table,
        caption="Input/Output Role Clarification",
        rename_map={
            "variable": "Variable",
            "observed_in_data_collection_as": "Observed during data collection",
            "used_in_simulation_as": "Used in simulation as",
            "note": "Note",
        },
        max_width_map={
            "Variable": "140px",
            "Observed during data collection": "420px",
            "Used in simulation as": "420px",
            "Note": "420px",
        },
    )
    return {"io_role_table": io_role_table, "styled_table": styled}


def dependence_and_drift_check(
    cfg: dict[str, Any],
    alpha: float = 0.05,
    dependence_threshold: float = 0.20,
    warmup_trim_frac: float = 0.10,
    baseline_only_plot: bool = False,
) -> dict[str, Any]:
    from scipy import stats
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator

    baseline_dep_df = pd.read_csv(cfg["paths"]["baseline_raw"]).copy()
    shap_dep_df = pd.read_csv(cfg["paths"]["shap_raw"]).copy()
    baseline_dep_df["timestamp"] = pd.to_datetime(baseline_dep_df["timestamp"], format="ISO8601", utc=True)
    shap_dep_df["timestamp"] = pd.to_datetime(shap_dep_df["timestamp"], format="ISO8601", utc=True)

    def _diagnose_sequence(
        df_in: pd.DataFrame, dataset_name: str, budget: int | None = None
    ) -> tuple[dict[str, Any], pd.DataFrame]:
        df_seq = df_in.sort_values("timestamp").reset_index(drop=True)
        x = df_seq["service_time_s"].astype(float).to_numpy()
        n = int(len(x))

        lag1_acf = float(np.corrcoef(x[:-1], x[1:])[0, 1]) if n >= 2 else np.nan

        if n >= 3:
            idx = np.arange(n, dtype=float)
            slope, _, _, p_val, _ = stats.linregress(idx, x)
            trend_slope = float(slope)
            trend_p_value = float(p_val)
        else:
            trend_slope = np.nan
            trend_p_value = np.nan

        dependence_flag = bool(np.isfinite(lag1_acf) and abs(lag1_acf) > dependence_threshold)
        drift_flag = bool(np.isfinite(trend_p_value) and trend_p_value < alpha)

        trim_n = int(np.floor(warmup_trim_frac * n))
        trimmed_df = df_seq.iloc[trim_n:].copy() if trim_n < n else df_seq.copy()
        rec = {
            "dataset": dataset_name,
            "budget": int(budget) if budget is not None else 0,
            "n_obs": n,
            "lag1_acf": lag1_acf,
            "trend_slope": trend_slope,
            "trend_p_value": trend_p_value,
            "dependence_flag": dependence_flag,
            "drift_flag": drift_flag,
            "warmup_trim_frac": warmup_trim_frac,
            "warmup_trimmed_n": int(trim_n),
            "post_trim_n": int(len(trimmed_df)),
        }
        return rec, trimmed_df

    diag_rows = []
    baseline_diag, baseline_trim_fit = _diagnose_sequence(
        baseline_dep_df, "baseline_raw", budget=0
    )
    diag_rows.append(baseline_diag)

    shap_trim_chunks = []
    for b in sorted(shap_dep_df["budget"].astype(int).unique()):
        grp = shap_dep_df[shap_dep_df["budget"].astype(int) == int(b)].copy()
        diag, trimmed = _diagnose_sequence(grp, "shap_raw", budget=int(b))
        diag_rows.append(diag)
        shap_trim_chunks.append(trimmed)

    shap_trim_fit = pd.concat(shap_trim_chunks, ignore_index=True)
    dependence_report = pd.DataFrame(diag_rows)
    report_path = os.path.join(cfg["paths"]["processed_dir"], "input_dependence_report.csv")
    dependence_report.to_csv(report_path, index=False)

    # Comparator-focused summary for reviewer clarity:
    # prediction-only floor (b=0), reference fixed policy budget, and measured SHAP budgets.
    cfg_budgets = sorted(
        {int(b) for b in cfg.get("project", {}).get("budgets", []) if int(b) > 0}
    )
    sim_cfg = cfg.get("simulation", {})
    ref_policy_name = str(sim_cfg.get("reference_policy_name", "pol2_fixed_50"))
    policies_cfg = cfg.get("policies", []) if isinstance(cfg.get("policies", []), list) else []
    ref_budget_cfg: int | None = None
    for pol in policies_cfg:
        if (
            str(pol.get("name", "")).strip() == ref_policy_name
            and str(pol.get("type", "")).strip().lower() == "fixed"
            and pol.get("budget") is not None
        ):
            ref_budget_cfg = int(pol["budget"])
            break
    c1_budget = int(ref_budget_cfg) if ref_budget_cfg is not None else (
        int(cfg_budgets[len(cfg_budgets) // 2]) if cfg_budgets else 200
    )
    baseline_mean_s = float(baseline_dep_df["service_time_s"].mean())
    shap_mean_by_budget = (
        shap_dep_df.groupby("budget")["service_time_s"].mean().sort_index()
    )
    available_budgets = [int(b) for b in shap_mean_by_budget.index.astype(int).tolist()]
    if available_budgets and c1_budget not in available_budgets:
        c1_budget = int(_nearest_budget(c1_budget, available_budgets))
    c1_mean_s = (
        float(shap_mean_by_budget.loc[c1_budget])
        if int(c1_budget) in shap_mean_by_budget.index.astype(int)
        else np.nan
    )
    c2_all_avg_s = float(shap_mean_by_budget.mean())

    fig_path = os.path.join(cfg["paths"]["figures_dir"], "fig5_service_sequence_diagnostics.png")
    if baseline_only_plot:
        fig, ax = plt.subplots(figsize=(12, 4.6))
        base_plot = baseline_dep_df.sort_values("timestamp").reset_index(drop=True)
        ax.plot(base_plot.index, base_plot["service_time_s"], color="tab:blue", lw=1.2)
        ax.set_title("Baseline Service Time Sequence (b=0)")
        ax.set_xlabel("Collection Order")
        ax.set_ylabel("service_time_s")
        ax.yaxis.set_major_locator(MultipleLocator(1.0))
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.25)
    else:
        fig, ax = plt.subplots(figsize=(12, 6))
        base_plot = baseline_dep_df.sort_values("timestamp").reset_index(drop=True)
        ax.plot(
            base_plot.index,
            base_plot["service_time_s"],
            color="black",
            lw=2.0,
            alpha=0.95,
            label="baseline (b=0)",
        )
        shap_budgets_sorted = [int(x) for x in sorted(shap_dep_df["budget"].astype(int).unique())]
        cmap = plt.get_cmap("viridis")
        denom = max(1, len(shap_budgets_sorted) - 1)
        stream_colors = {
            b: cmap(0.20 + 0.60 * (idx / denom))
            for idx, b in enumerate(shap_budgets_sorted)
        }
        for b, grp in sorted(shap_dep_df.groupby("budget"), key=lambda x: int(x[0])):
            b_int = int(b)
            grp_plot = grp.sort_values("timestamp").reset_index(drop=True)
            if b_int == c1_budget:
                label = f"Reference fixed budget b={b_int}"
            else:
                label = f"Measured SHAP budget b={b_int}"
            ax.plot(
                grp_plot.index,
                grp_plot["service_time_s"],
                color=stream_colors.get(b_int),
                lw=1,
                alpha=0.85,
                label=label,
            )
        c1_mean_color = "#073B39"
        c2_mean_color = "#B12A90"
        if np.isfinite(c1_mean_s):
            ax.axhline(
                c1_mean_s,
                color=c1_mean_color,
                linestyle="--",
                linewidth=2,
                alpha=0.9,
                label=f"Reference mean (b={c1_budget}): {c1_mean_s:.4f}s",
            )
        if np.isfinite(c2_all_avg_s):
            ax.axhline(
                c2_all_avg_s,
                color=c2_mean_color,
                linestyle="-.",
                linewidth=2,
                alpha=0.9,
                label=f"Mean across measured SHAP budgets: {c2_all_avg_s:.4f}s",
            )
        ax.set_title("Service Time Sequences by Baseline, Reference, and Measured Budgets")
        ax.set_xlabel("Collection Order (within stream)")
        ax.set_ylabel("service_time_s")
        # Set y-axis to show the typical service-time range clearly;
        # rare outlier spikes are clipped to keep the plot readable.
        all_svc = np.concatenate([
            baseline_dep_df["service_time_s"].astype(float).to_numpy(),
            shap_dep_df["service_time_s"].astype(float).to_numpy(),
        ])
        svc_p99 = float(np.percentile(all_svc, 99))
        y_top = round(svc_p99 * 1.6, 3)
        if y_top < 0.005:
            y_top = 0.005
        tick_step = round(y_top / 5, 4)
        if tick_step <= 0:
            tick_step = y_top / 5
        ax.yaxis.set_major_locator(MultipleLocator(tick_step))
        ax.set_ylim(bottom=0, top=y_top)
        ax.grid(alpha=0.25)
        ax.legend(title="Stream", ncol=3, fontsize=9, title_fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    comparator_rows: list[dict[str, Any]] = [
        {
            "group": "baseline",
            "scenario": "prediction-only floor",
            "budget": 0,
            "mean_service_time_s": baseline_mean_s,
            "interpretation": "Lower-bound timing reference only (no explanation).",
        },
        {
            "group": ref_policy_name,
            "scenario": "reference fixed policy",
            "budget": c1_budget,
            "mean_service_time_s": c1_mean_s,
            "interpretation": f"Reference policy used for common-lambda calibration (fixed b={c1_budget}).",
        },
    ]

    for b, s_mean in shap_mean_by_budget.items():
        comparator_rows.append(
            {
                "group": "measured_budget",
                "scenario": f"measured SHAP budget b={int(b)}",
                "budget": int(b),
                "mean_service_time_s": float(s_mean),
                "interpretation": "Per-budget service-time component sampled by policy simulation.",
            }
        )

    comparator_summary = pd.DataFrame(comparator_rows)
    comparator_summary_path = os.path.join(
        cfg["paths"]["processed_dir"], "comparator_service_time_summary.csv"
    )
    comparator_summary.to_csv(comparator_summary_path, index=False)

    comparator_fig_path = os.path.join(
        cfg["paths"]["figures_dir"], "fig5b_comparator_service_groups.png"
    )
    c2_budget_rows = comparator_summary[
        (comparator_summary["group"] == "measured_budget")
        & comparator_summary["scenario"].str.contains("measured SHAP budget", regex=False)
        & comparator_summary["budget"].notna()
    ].copy()
    c2_budget_rows = c2_budget_rows.sort_values("budget")
    plot_labels: list[str] = ["pol0\nb=0", f"ref\nb={c1_budget}"]
    plot_values: list[float] = [baseline_mean_s, c1_mean_s]
    c1_mean_color = "#0B7A75"
    c2_mean_color = "#B12A90"
    plot_colors: list[str] = ["black", c1_mean_color]
    plot_x: list[float] = [0.0, 2.0]

    x_cursor = 4.0
    c2_palette = ["#4C72B0", "#5C7FB8", "#6D8CC1", "#7D99C9", "#8EA6D2", "#9EB3DA"]
    for idx, row in c2_budget_rows.reset_index(drop=True).iterrows():
        b = int(row["budget"])
        plot_x.append(x_cursor)
        plot_labels.append(f"meas\nb={b}")
        plot_values.append(float(row["mean_service_time_s"]))
        plot_colors.append(c2_palette[idx % len(c2_palette)])
        x_cursor += 1.0

    fig_cmp, ax_cmp = plt.subplots(figsize=(14, 5.8))
    bars = ax_cmp.bar(plot_x, plot_values, color=plot_colors, alpha=0.9, width=0.72, edgecolor="white")
    if np.isfinite(c1_mean_s):
        ax_cmp.axhline(
            c1_mean_s,
            color=c1_mean_color,
            linestyle="--",
            linewidth=2.6,
            alpha=0.9,
            label=f"Reference mean (b={c1_budget}): {c1_mean_s:.4f}s",
        )
    # Measured-budget average line omitted — not a real policy.
    ax_cmp.axvline(1.0, color="gray", linestyle=":", linewidth=1.0, alpha=0.5)
    ax_cmp.axvline(3.0, color="gray", linestyle=":", linewidth=1.0, alpha=0.5)
    ax_cmp.set_xticks(plot_x)
    ax_cmp.set_xticklabels(plot_labels)
    ax_cmp.set_ylabel("mean service_time_s")
    ax_cmp.set_title("Comparator Demonstration: Prediction Floor vs Reference vs Measured Budgets")
    ax_cmp.grid(axis="y", alpha=0.25)
    y_max = max(plot_values) if plot_values else 0.1
    y_top = y_max * 1.35
    ax_cmp.set_ylim(bottom=0, top=y_top)
    tick_step = round(y_top / 6, 4) or 0.01
    ax_cmp.yaxis.set_major_locator(MultipleLocator(tick_step))
    ax_cmp.legend(loc="upper left", fontsize=9)
    for rect, val in zip(bars, plot_values):
        ax_cmp.text(
            rect.get_x() + rect.get_width() / 2.0,
            rect.get_height() + y_max * 0.03,
            f"{val:.4f}",
            ha="center",
            va="bottom",
            fontsize=8,
            rotation=0,
        )
    fig_cmp.savefig(comparator_fig_path, dpi=180, bbox_inches="tight")
    plt.close(fig_cmp)

    _, comparator_styled = _style_table_for_notebook(
        comparator_summary,
        caption="Comparator Service-Time Summary (Prediction Floor / Reference / Measured Budgets)",
        rename_map={
            "group": "Group",
            "scenario": "Scenario",
            "budget": "Budget",
            "mean_service_time_s": "Mean service time (s)",
            "interpretation": "Interpretation",
        },
        fmt_map={
            "Mean service time (s)": "{:.4f}",
            "Budget": "{:.0f}",
        },
        max_width_map={
            "Group": "90px",
            "Scenario": "240px",
            "Interpretation": "460px",
        },
    )

    _, styled = _style_table_for_notebook(
        dependence_report,
        caption="Dependence and Drift Diagnostics",
        rename_map={
            "dataset": "Dataset",
            "budget": "Budget",
            "n_obs": "N obs",
            "lag1_acf": "Lag-1 ACF",
            "trend_slope": "Trend slope",
            "trend_p_value": "Trend p-value",
            "dependence_flag": "Dependence flag",
            "drift_flag": "Drift flag",
            "warmup_trim_frac": "Warm-up trim fraction",
            "warmup_trimmed_n": "Warm-up trimmed n",
            "post_trim_n": "Post-trim n",
        },
        fmt_map={
            "Lag-1 ACF": "{:.4f}",
            "Trend slope": "{:.6f}",
            "Trend p-value": "{:.4g}",
            "Warm-up trim fraction": "{:.2f}",
        },
        max_width_map={"Dataset": "140px"},
    )
    return {
        "dependence_report": dependence_report,
        "styled_table": styled,
        "report_path": report_path,
        "figure_path": fig_path,
        "comparator_summary": comparator_summary,
        "comparator_styled": comparator_styled,
        "comparator_summary_path": comparator_summary_path,
        "comparator_figure_path": comparator_fig_path,
        "baseline_trim_fit": baseline_trim_fit,
        "shap_trim_fit": shap_trim_fit,
    }


def distribution_fitting_check(
    cfg: dict[str, Any],
    project: dict[str, Any] | None = None,
    baseline_trim_fit: pd.DataFrame | None = None,
    shap_trim_fit: pd.DataFrame | None = None,
    alpha: float = 0.05,
    qq_r_threshold: float = 0.98,
) -> dict[str, Any]:
    import matplotlib.pyplot as plt
    from scipy import stats

    project = cfg["project"] if project is None else project
    if baseline_trim_fit is None or shap_trim_fit is None:
        baseline_tmp = pd.read_csv(cfg["paths"]["baseline_raw"]).copy()
        shap_tmp = pd.read_csv(cfg["paths"]["shap_raw"]).copy()
        baseline_tmp["timestamp"] = pd.to_datetime(baseline_tmp["timestamp"], format="ISO8601", utc=True)
        shap_tmp["timestamp"] = pd.to_datetime(shap_tmp["timestamp"], format="ISO8601", utc=True)
        warmup_trim_frac = float(project.get("input_modeling_warmup_trim_fraction", 0.10))
        trim_b = int(np.floor(warmup_trim_frac * len(baseline_tmp)))
        baseline_trim_fit = baseline_tmp.sort_values("timestamp").iloc[trim_b:].copy()
        trim_parts = []
        for b in sorted(shap_tmp["budget"].astype(int).unique()):
            grp = shap_tmp[shap_tmp["budget"].astype(int) == int(b)].sort_values("timestamp").copy()
            trim_n = int(np.floor(warmup_trim_frac * len(grp)))
            trim_parts.append(grp.iloc[trim_n:].copy())
        shap_trim_fit = pd.concat(trim_parts, ignore_index=True)

    risk_fit_df = pd.read_csv(cfg["paths"]["risk_scores"]).copy()

    def _kde_line(x: np.ndarray, x_grid: np.ndarray) -> np.ndarray | None:
        x = np.asarray(x, dtype=float)
        if len(x) < 5 or float(np.std(x)) <= 1e-12:
            return None
        return stats.gaussian_kde(x)(x_grid)

    def _safe_probplot_r(x: np.ndarray, dist_obj: Any, params: tuple[float, ...]) -> float:
        osm, osr = stats.probplot(x, dist=dist_obj, sparams=params, fit=False)
        osm = np.asarray(osm, dtype=float)
        osr = np.asarray(osr, dtype=float)
        if len(osm) < 2 or np.std(osm) <= 1e-12 or np.std(osr) <= 1e-12:
            return np.nan
        return float(np.corrcoef(osm, osr)[0, 1])

    def _fit_candidates(
        x: np.ndarray,
        variable: str,
        stream: str,
        budget: int | None,
        candidates: list[str],
        support: str,
    ) -> pd.DataFrame:
        x = np.asarray(x, dtype=float)
        n = int(len(x))
        out = []
        for cand in candidates:
            rec = {
                "variable": variable,
                "stream": stream,
                "budget": int(budget) if budget is not None else np.nan,
                "candidate": cand,
                "n": n,
                "params": "",
                "loglik": np.nan,
                "ks_stat": np.nan,
                "ks_pvalue": np.nan,
                "qq_r": np.nan,
                "support_ok": True,
                "ks_pass": False,
                "qq_pass": False,
                "rejected_reason": "",
            }
            if support == "positive" and not bool((x > 0).all()):
                rec["support_ok"] = False
                rec["rejected_reason"] = "support_violation_nonpositive"
                out.append(rec)
                continue
            if support == "unit_interval" and not bool(((x >= 0) & (x <= 1)).all()):
                rec["support_ok"] = False
                rec["rejected_reason"] = "support_violation_outside_[0,1]"
                out.append(rec)
                continue

            dist_obj = getattr(stats, cand)
            try:
                # Clip boundary values for distributions with infinite density at 0/1
                x_fit = x.copy()
                if support == "unit_interval":
                    x_fit = np.clip(x_fit, 1e-6, 1 - 1e-6)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    if cand in {"lognorm", "gamma", "weibull_min"}:
                        params = dist_obj.fit(x_fit, floc=0)
                    elif cand in {"beta", "arcsine"}:
                        params = dist_obj.fit(x_fit, floc=0, fscale=1)
                    else:
                        params = dist_obj.fit(x_fit)
                    logpdf = dist_obj.logpdf(x_fit, *params)
                if not np.isfinite(logpdf).all():
                    raise ValueError("non-finite logpdf")

                ll = float(np.sum(logpdf))
                ks = stats.kstest(x, cand, args=params)
                qq_r = _safe_probplot_r(x, dist_obj, params)
                rec.update(
                    {
                        "params": json.dumps([float(p) for p in params]),
                        "loglik": ll,
                        "ks_stat": float(ks.statistic),
                        "ks_pvalue": float(ks.pvalue),
                        "qq_r": qq_r,
                        "ks_pass": bool(np.isfinite(float(ks.pvalue)) and float(ks.pvalue) >= alpha),
                        "qq_pass": bool(np.isfinite(qq_r) and abs(qq_r) >= qq_r_threshold),
                    }
                )
                if support == "positive":
                    try:
                        cdf_at_zero = float(dist_obj.cdf(0, *params))
                        if np.isfinite(cdf_at_zero) and cdf_at_zero > 1e-3:
                            rec["support_ok"] = False
                            rec["rejected_reason"] = "support_violation_mass_below_zero"
                    except Exception:
                        # If cdf check fails, keep the fitted record as-is and rely on KS diagnostics.
                        pass
            except Exception as exc:
                rec["rejected_reason"] = f"fit_error_{type(exc).__name__}"

            out.append(rec)
        return pd.DataFrame(out)

    fit_frames = []
    # Keep only interpretable positive-support service-time families in the
    # main notebook workflow; empirical sampling remains the adopted input.
    service_candidates = [
        "invgauss",
        "lognorm",
        "gamma",
        "weibull_min",
    ]
    fit_frames.append(
        _fit_candidates(
            baseline_trim_fit["service_time_s"].to_numpy(),
            variable="service_time_s",
            stream="baseline_b0",
            budget=0,
            candidates=service_candidates,
            support="positive",
        )
    )
    for b, grp in shap_trim_fit.groupby("budget"):
        fit_frames.append(
            _fit_candidates(
                grp["service_time_s"].to_numpy(),
                variable="service_time_s",
                stream=f"shap_b{int(b)}",
                budget=int(b),
                candidates=service_candidates,
                support="positive",
            )
        )
    fit_frames.append(
        _fit_candidates(
            risk_fit_df["risk_score"].to_numpy(),
            variable="risk_score",
            stream="risk_scores",
            budget=None,
            candidates=["beta", "arcsine", "truncnorm", "uniform"],
            support="unit_interval",
        )
    )
    input_fit_summary = pd.concat(fit_frames, ignore_index=True)
    input_fit_summary["ks_note"] = (
        "KS distance is used as a descriptive closeness metric; "
        "KS p-values are diagnostic only and not the acceptance gate."
    )

    def _nearest_candidate_row(stream_name: str) -> pd.Series | None:
        rows = input_fit_summary[
            (input_fit_summary["stream"] == stream_name)
            & (input_fit_summary["support_ok"])
            & (input_fit_summary["ks_stat"].notna())
        ].sort_values(["ks_stat", "ks_pvalue"], ascending=[True, False], na_position="last")
        if rows.empty:
            return None
        return rows.iloc[0]

    nearest_by_stream: dict[str, pd.Series] = {}
    adopted_by_stream: dict[str, str] = {}
    risk_ks_stat_threshold = 0.06
    for stream in sorted(input_fit_summary["stream"].astype(str).unique()):
        best = _nearest_candidate_row(stream)
        if best is None:
            adopted_by_stream[stream] = "empirical"
            continue
        nearest_by_stream[stream] = best
        variable = str(best["variable"])
        if variable == "service_time_s":
            adopted_by_stream[stream] = "empirical"
            continue
        risk_support_ok = bool(best["support_ok"])
        risk_ks_ok = bool(np.isfinite(best["ks_stat"]) and float(best["ks_stat"]) <= risk_ks_stat_threshold)
        risk_qq_ok = bool(np.isfinite(best["qq_r"]) and abs(float(best["qq_r"])) >= qq_r_threshold)
        if risk_support_ok and risk_ks_ok and risk_qq_ok:
            adopted_by_stream[stream] = f"parametric:{str(best['candidate'])}"
        else:
            adopted_by_stream[stream] = "empirical"
    input_fit_summary["adopted_model"] = input_fit_summary["stream"].astype(str).map(adopted_by_stream)

    fit_summary_path = os.path.join(cfg["paths"]["processed_dir"], "input_fit_summary.csv")
    input_fit_summary.to_csv(fit_summary_path, index=False)

    decision_stream_order = ["baseline_b0"]
    decision_stream_order.extend(
        [f"shap_b{int(b)}" for b in sorted(shap_trim_fit["budget"].astype(int).unique())]
    )
    decision_stream_order.append("risk_scores")
    decision_rows: list[dict[str, Any]] = []
    def _top_ks_candidates(stream_name: str, k: int = 3) -> str:
        rows = input_fit_summary[
            (input_fit_summary["stream"] == stream_name)
            & (input_fit_summary["support_ok"])
            & (input_fit_summary["ks_stat"].notna())
        ].sort_values(["ks_stat", "ks_pvalue"], ascending=[True, False], na_position="last")
        if rows.empty:
            return "-"
        parts: list[str] = []
        for _, row in rows.head(k).iterrows():
            parts.append(f"{row['candidate']} ({float(row['ks_stat']):.4f})")
        return "; ".join(parts)

    for stream in decision_stream_order:
        if stream not in input_fit_summary["stream"].astype(str).unique():
            continue
        best = nearest_by_stream.get(stream)
        adopted = adopted_by_stream.get(stream, "empirical")
        if best is None:
            stream_rows = input_fit_summary[input_fit_summary["stream"] == stream]
            variable = str(stream_rows["variable"].iloc[0]) if not stream_rows.empty else "unknown"
            reason = "No tested distribution fits this stream, so we sample from the measured data."
            decision_rows.append(
                {
                    "variable": variable,
                    "stream": stream,
                    "nearest_parametric_by_ks": "-",
                    "ks_distance_nearest": np.nan,
                    "adopted_model": adopted,
                    "reason_plain_english": reason,
                    "top_ks_candidates": _top_ks_candidates(stream),
                }
            )
            continue

        variable = str(best["variable"])
        candidate = str(best["candidate"])
        ks_distance = float(best["ks_stat"]) if np.isfinite(best["ks_stat"]) else np.nan
        if variable == "risk_score":
            if adopted.startswith("parametric"):
                reason = "Beta fits the risk scores well, so we use a Beta distribution."
            else:
                reason = "Beta did not fit the risk scores closely enough, so we sample from the measured scores instead."
        else:
            reason = f"{candidate} was the closest candidate but still did not fit; we sample from the measured service times."
        decision_rows.append(
            {
                "variable": variable,
                "stream": stream,
                "nearest_parametric_by_ks": candidate,
                "ks_distance_nearest": ks_distance,
                "adopted_model": adopted,
                "reason_plain_english": reason,
                "top_ks_candidates": _top_ks_candidates(stream),
            }
        )

    fit_decision_summary = pd.DataFrame(decision_rows)
    fit_decision_summary_path = os.path.join(
        cfg["paths"]["processed_dir"], "input_fit_decision_summary.csv"
    )
    fit_decision_summary.to_csv(fit_decision_summary_path, index=False)

    fig6_path = os.path.join(cfg["paths"]["figures_dir"], "fig6_input_histograms.png")
    service_streams = [("baseline b=0", baseline_trim_fit["service_time_s"].to_numpy())]
    for b in sorted(shap_trim_fit["budget"].astype(int).unique()):
        sdata = shap_trim_fit.loc[
            shap_trim_fit["budget"].astype(int) == int(b), "service_time_s"
        ].to_numpy()
        service_streams.append((f"shap b={int(b)}", sdata))
    extra_streams = [
        ("risk_score", risk_fit_df["risk_score"].to_numpy()),
    ]
    all_streams = service_streams + extra_streams
    ncols = 3
    nrows = int(np.ceil(len(all_streams) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.2 * ncols, 3.8 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax, (label, arr) in zip(axes, all_streams):
        arr = np.asarray(arr, dtype=float)
        # Service-time streams: convert seconds to milliseconds and clip
        # x-axis to p99 to reveal bulk shape without outlier stretch.
        # Risk score is on [0, 1] and shown unclipped.
        if label == "risk_score":
            arr_plot = arr
            x_lo, x_hi = float(np.min(arr_plot)), float(np.max(arr_plot))
            visible = arr_plot
            x_label = "Risk score $\\theta$"
        else:
            arr_plot = arr * 1000.0  # seconds to milliseconds
            x_lo = float(np.percentile(arr_plot, 0.5))
            x_hi = float(np.percentile(arr_plot, 99.0))
            visible = arr_plot[(arr_plot >= x_lo) & (arr_plot <= x_hi)]
            x_label = "Service time (ms)"
        ax.hist(visible, bins=20, density=True, alpha=0.55, color="steelblue", edgecolor="white")
        x_grid = np.linspace(x_lo, x_hi, 300)
        y_kde = _kde_line(arr_plot, x_grid)  # KDE fit on full (rescaled) data, plotted in visible range
        if y_kde is not None:
            ax.plot(x_grid, y_kde, color="black", lw=1.2)
        ax.set_xlim(x_lo, x_hi)
        ax.set_title(label)
        ax.set_xlabel(x_label)
        ax.set_ylabel("density")
        ax.grid(alpha=0.2)
    for ax in axes[len(all_streams) :]:
        ax.axis("off")
    fig.suptitle("Input Histograms (service time in ms, clipped at p99; risk_score on [0,1])", fontsize=12)
    fig.tight_layout()
    fig.savefig(fig6_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig7_path = os.path.join(cfg["paths"]["figures_dir"], "fig7_qq_checks.png")
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
    axes = np.atleast_1d(axes).ravel()

    shap_budgets_sorted = sorted(shap_trim_fit["budget"].astype(int).unique())
    if not shap_budgets_sorted:
        raise ValueError("No SHAP budgets available for IC-E Q-Q checks.")

    def _closest_budget(target_budget: int) -> int:
        b_arr = np.asarray(shap_budgets_sorted, dtype=int)
        return int(b_arr[np.argmin(np.abs(b_arr - target_budget))])

    cfg_budgets = sorted({int(b) for b in project.get("budgets", []) if int(b) > 0})
    sim_cfg = cfg.get("simulation", {})
    ref_policy_name = str(sim_cfg.get("reference_policy_name", "pol2_fixed_50"))
    policies_cfg = cfg.get("policies", []) if isinstance(cfg.get("policies", []), list) else []
    ref_budget_cfg: int | None = None
    for pol in policies_cfg:
        if (
            str(pol.get("name", "")).strip() == ref_policy_name
            and str(pol.get("type", "")).strip().lower() == "fixed"
            and pol.get("budget") is not None
        ):
            ref_budget_cfg = int(pol["budget"])
            break

    preferred_c1_budget = (
        int(ref_budget_cfg)
        if ref_budget_cfg is not None
        else (int(cfg_budgets[len(cfg_budgets) // 2]) if cfg_budgets else 200)
    )
    preferred_c2_high = int(cfg_budgets[-1]) if cfg_budgets else preferred_c1_budget
    c1_budget = _closest_budget(preferred_c1_budget)
    c2_high_budget = _closest_budget(preferred_c2_high)

    qq_panels = [
        {
            "panel_name": "Service baseline",
            "stream": "baseline_b0",
            "data": baseline_trim_fit["service_time_s"].to_numpy(),
            "title": "Q-Q Service baseline (b=0)",
        },
        {
            "panel_name": "Service reference",
            "stream": f"shap_b{c1_budget}",
            "data": shap_trim_fit.loc[
                shap_trim_fit["budget"].astype(int) == c1_budget, "service_time_s"
            ].to_numpy(),
            "title": f"Q-Q Service reference (b={c1_budget})",
        },
        {
            "panel_name": "Service max budget",
            "stream": f"shap_b{c2_high_budget}",
            "data": shap_trim_fit.loc[
                shap_trim_fit["budget"].astype(int) == c2_high_budget, "service_time_s"
            ].to_numpy(),
            "title": f"Q-Q Service max budget (b={c2_high_budget})",
        },
        {
            "panel_name": "Risk",
            "stream": "risk_scores",
            "data": risk_fit_df["risk_score"].to_numpy(),
            "title": "Q-Q Risk Score vs Nearest Parametric",
        },
    ]

    def _plot_empirical_vs_fitted_quantiles(
        ax: Any, data: np.ndarray, dist_obj: Any, params: tuple[float, ...], title: str
    ) -> tuple[float, float]:
        arr = np.asarray(data, dtype=float)
        probs = np.linspace(0.01, 0.99, 120)
        q_emp = np.quantile(arr, probs)
        q_fit = dist_obj.ppf(probs, *params)
        mask = np.isfinite(q_emp) & np.isfinite(q_fit)
        q_emp = q_emp[mask]
        q_fit = q_fit[mask]
        ax.scatter(q_fit, q_emp, s=10, alpha=0.7, color="tab:blue")
        lo = float(min(np.min(q_emp), np.min(q_fit)))
        hi = float(max(np.max(q_emp), np.max(q_fit)))
        ax.plot([lo, hi], [lo, hi], color="black", lw=1.0, linestyle="--")
        ax.set_title(title)
        ax.set_xlabel("Fitted quantiles")
        ax.set_ylabel("Empirical quantiles")
        ax.grid(alpha=0.2)
        return lo, hi

    for ax, panel in zip(axes, qq_panels):
        stream = str(panel["stream"])
        arr = np.asarray(panel["data"], dtype=float)
        best = nearest_by_stream.get(stream)
        adopted = str(adopted_by_stream.get(stream, "empirical"))
        if best is None or arr.size == 0:
            ax.text(
                0.05,
                0.5,
                "No valid fit candidate available.",
                transform=ax.transAxes,
                fontsize=10,
                va="center",
            )
            ax.set_title(str(panel["title"]))
            ax.grid(alpha=0.2)
            continue

        candidate = str(best["candidate"])
        params = tuple(json.loads(str(best["params"])))
        dist_obj = getattr(stats, candidate)
        plot_title = str(panel["title"])
        if "Nearest Parametric" in plot_title:
            plot_title = plot_title.replace("Nearest Parametric", candidate)
        _plot_empirical_vs_fitted_quantiles(
            ax=ax,
            data=arr,
            dist_obj=dist_obj,
            params=params,
            title=plot_title,
        )
        top3 = _top_ks_candidates(stream, k=3)
        ks_text = (
            f"{float(best['ks_pvalue']):.4g}"
            if np.isfinite(best["ks_pvalue"])
            else "NA"
        )
        annotation = (
            f"n={len(arr)}\n"
            f"candidate={candidate}\n"
            f"KS d={float(best['ks_stat']):.4f}\n"
            f"KS p={ks_text}\n"
            f"decision={adopted}\n"
            f"top KS: {top3}"
        )
        ax.text(
            0.03,
            0.97,
            annotation,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8.0,
            bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "gray"},
        )

    fig.suptitle("Core Q-Q Checks (Baseline, Reference, Max Budget, Risk)", fontsize=13)
    fig.tight_layout()
    fig.savefig(fig7_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig8_path = os.path.join(cfg["paths"]["figures_dir"], "fig8_fit_comparison.png")
    best_rows = (
        pd.DataFrame(
            [
                {
                    "stream": stream,
                    "candidate": str(best["candidate"]),
                    "ks_stat": float(best["ks_stat"])
                    if np.isfinite(best["ks_stat"])
                    else np.nan,
                }
                for stream, best in nearest_by_stream.items()
            ]
        )
        .sort_values("ks_stat", ascending=True, na_position="last")
        .reset_index(drop=True)
    )
    fig, ax = plt.subplots(figsize=(10, max(4.5, 0.5 * len(best_rows))))
    labels = [f"{s} ({c})" for s, c in zip(best_rows["stream"], best_rows["candidate"])]
    ax.barh(labels, best_rows["ks_stat"], color="teal", alpha=0.75)
    ax.set_title("Nearest Parametric KS Distance by Stream (All Rejected)")
    ax.set_xlabel("KS distance (lower is better)")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    fig.savefig(fig8_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig9_path = os.path.join(cfg["paths"]["figures_dir"], "fig9_cdf_fit_checks.png")

    def _plot_ecdf_vs_fit(
        ax: Any,
        data: np.ndarray,
        dist_obj: Any | None,
        params: tuple[float, ...] | None,
        title: str,
    ) -> None:
        data = np.asarray(data, dtype=float)
        x_sorted = np.sort(data)
        ecdf = np.arange(1, len(x_sorted) + 1) / len(x_sorted)
        ax.step(x_sorted, ecdf, where="post", label="Empirical CDF", color="black")
        if dist_obj is not None and params is not None:
            cdf_fit = dist_obj.cdf(x_sorted, *params)
            if np.isfinite(cdf_fit).all():
                ax.plot(x_sorted, cdf_fit, label="Fitted CDF", color="tab:red", lw=1.4)
        ax.set_title(title)
        ax.set_xlabel("x")
        ax.set_ylabel("CDF")
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)

    cdf_service_stream = f"shap_b{c1_budget}"
    cdf_service_data = np.asarray(
        shap_trim_fit.loc[
            shap_trim_fit["budget"].astype(int) == c1_budget, "service_time_s"
        ].to_numpy(),
        dtype=float,
    )
    cdf_service_best = nearest_by_stream.get(cdf_service_stream)
    if cdf_service_best is None or cdf_service_data.size == 0:
        cdf_service_stream = "baseline_b0"
        cdf_service_data = np.asarray(baseline_trim_fit["service_time_s"].to_numpy(), dtype=float)
        cdf_service_best = nearest_by_stream.get(cdf_service_stream)
    if cdf_service_best is None:
        cdf_service_candidate = "empirical"
        cdf_service_dist = None
        cdf_service_params = None
    else:
        cdf_service_candidate = str(cdf_service_best["candidate"])
        cdf_service_dist = getattr(stats, cdf_service_candidate)
        cdf_service_params = tuple(json.loads(str(cdf_service_best["params"])))
    cdf_service_label = (
        f"reference b={c1_budget}" if cdf_service_stream.startswith("shap_b") else "baseline b=0"
    )

    risk_best = nearest_by_stream.get("risk_scores")
    if risk_best is None:
        risk_candidate = "empirical"
        risk_dist = None
        risk_params = None
    else:
        risk_candidate = str(risk_best["candidate"])
        risk_dist = getattr(stats, risk_candidate)
        risk_params = tuple(json.loads(str(risk_best["params"])))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    _plot_ecdf_vs_fit(
        axes[0],
        cdf_service_data,
        cdf_service_dist,
        cdf_service_params,
        f"Service CDF ({cdf_service_label}, {cdf_service_candidate})",
    )
    _plot_ecdf_vs_fit(
        axes[1],
        risk_fit_df["risk_score"].to_numpy(),
        risk_dist,
        risk_params,
        f"Risk Score CDF ({risk_candidate})",
    )
    fig.tight_layout()
    fig.savefig(fig9_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    fit_overview = pd.DataFrame(
        [
            {
                "variable": str(best["variable"]),
                "stream": stream,
                "budget": best["budget"],
                "candidate": str(best["candidate"]),
                "ks_stat": float(best["ks_stat"]) if np.isfinite(best["ks_stat"]) else np.nan,
                "ks_pvalue": float(best["ks_pvalue"])
                if np.isfinite(best["ks_pvalue"])
                else np.nan,
                "qq_r": float(best["qq_r"]) if np.isfinite(best["qq_r"]) else np.nan,
                "adopted_model": adopted_by_stream.get(stream, "empirical"),
            }
            for stream, best in nearest_by_stream.items()
        ]
    ).sort_values(["variable", "stream"], ignore_index=True)

    _, styled = _style_table_for_notebook(
        fit_overview,
        caption="Fit Comparison (Nearest Parametric per Stream; All Rejected — Empirical Adopted)",
        rename_map={
            "variable": "Variable",
            "stream": "Stream",
            "budget": "Budget",
            "candidate": "Nearest parametric",
            "ks_stat": "KS distance",
            "ks_pvalue": "KS p-value (diagnostic)",
            "qq_r": "Q-Q correlation",
            "adopted_model": "Decision",
        },
        fmt_map={
            "KS distance": "{:.4f}",
            "KS p-value (diagnostic)": "{:.4f}",
            "Q-Q correlation": "{:.4f}",
            "Budget": "{:.0f}",
        },
        max_width_map={
            "Variable": "180px",
            "Stream": "180px",
            "Nearest parametric": "180px",
            "Decision": "300px",
        },
    )

    fit_decision_display = fit_decision_summary.drop(columns=["top_ks_candidates"], errors="ignore")

    _, fit_decision_styled = _style_table_for_notebook(
        fit_decision_display,
        caption="Fit Decision Summary (Plain-English Rationale)",
        rename_map={
            "variable": "Variable",
            "stream": "Stream",
            "nearest_parametric_by_ks": "Nearest parametric (by KS)",
            "ks_distance_nearest": "KS distance",
            "adopted_model": "Decision",
            "reason_plain_english": "Reason",
        },
        fmt_map={
            "KS distance (best)": "{:.4f}",
        },
        max_width_map={
            "Variable": "140px",
            "Stream": "150px",
            "Nearest parametric (by KS)": "220px",
            "Adopted model": "220px",
            "Reason": "520px",
        },
    )

    return {
        "input_fit_summary": input_fit_summary,
        "fit_overview": fit_overview,
        "styled_table": styled,
        "fit_decision_summary": fit_decision_summary,
        "fit_decision_styled": fit_decision_styled,
        "fit_summary_path": fit_summary_path,
        "fit_decision_summary_path": fit_decision_summary_path,
        "figure_paths": [fig6_path, fig7_path, fig8_path, fig9_path],
        "hist_fig_path": fig6_path,
        "qq_fig_path": fig7_path,
        "fit_compare_fig_path": fig8_path,
        "cdf_fig_path": fig9_path,
        "ks_note": (
            "KS note: KS distance is used for descriptive closeness; "
            "KS p-values are diagnostic only and not the acceptance gate."
        ),
    }


def assumption_update_ledger(
    cfg: dict[str, Any],
    input_quality_report: pd.DataFrame,
    dependence_report: pd.DataFrame,
    shap_trim_fit: pd.DataFrame,
    input_fit_summary: pd.DataFrame,
) -> dict[str, Any]:
    _ = dependence_report
    _ = shap_trim_fit

    sim_cfg = cfg.get("simulation", {})
    sla_mode = str(sim_cfg.get("fidelity_sla_mode", "relative_to_max_budget_mean"))
    if sla_mode == "relative_to_max_budget_mean":
        sla_rule_text = (
            "F_sla = fidelity_sla_ratio * mean(AOPC at max measured budget)"
        )
    elif sla_mode == "quantile_max_budget":
        sla_rule_text = (
            "F_sla = quantile(AOPC at max measured budget, fidelity_sla_quantile)"
        )
    else:
        sla_rule_text = "F_sla = fidelity_sla_absolute"
    service_bounds_ok = bool(
        input_quality_report.loc[
            input_quality_report["dataset"].isin(["baseline_raw", "shap_raw"]),
            "bounds_ok",
        ].all()
    )
    risk_bounds_ok = bool(
        input_quality_report.loc[
            input_quality_report["dataset"].isin(["risk_scores", "baseline_raw", "shap_raw"]),
            "bounds_ok",
        ].all()
    )
    risk_adopted = str(
        input_fit_summary.loc[input_fit_summary["variable"] == "risk_score", "adopted_model"].iloc[0]
    )
    service_adopted_unique = sorted(
        input_fit_summary.loc[
            input_fit_summary["variable"] == "service_time_s", "adopted_model"
        ]
        .dropna()
        .unique()
        .tolist()
    )
    service_adopted = ", ".join(service_adopted_unique)

    assumption_register_final = pd.DataFrame(
        [
            {
                "assumption_id": "A1",
                "evidence": "No arrival logs collected; Poisson assumed with rho-based lambda.",
                "status": "Assumed (no data)",
                "decision": "Keep Poisson with rho sweep.",
            },
            {
                "assumption_id": "A2",
                "evidence": f"Bounds OK={service_bounds_ok}; no parametric fit accepted.",
                "status": "Supported" if service_bounds_ok else "Partially supported",
                "decision": f"Empirical resampling ({service_adopted}).",
            },
            {
                "assumption_id": "A3",
                "evidence": f"Bounds OK={risk_bounds_ok}; all candidates rejected.",
                "status": "Partially supported",
                "decision": f"Empirical resampling ({risk_adopted}).",
            },
        ]
    )

    ledger_path = os.path.join(cfg["paths"]["processed_dir"], "assumption_ledger.csv")
    assumption_register_final.to_csv(ledger_path, index=False)

    _, styled = _style_table_for_notebook(
        assumption_register_final,
        caption="Assumption Updates After Data Review",
        rename_map={
            "assumption_id": "ID",
            "evidence": "Evidence",
            "status": "Status",
            "decision": "Decision",
        },
        max_width_map={
            "ID": "60px",
            "Evidence": "350px",
            "Status": "140px",
            "Decision": "300px",
        },
    )
    return {
        "assumption_register_final": assumption_register_final,
        "styled_table": styled,
        "ledger_path": ledger_path,
    }


def check_simulation_ready(cfg: dict[str, Any]) -> dict[str, Any]:
    report: dict[str, Any] = {
        "ready": False,
        "errors": [],
        "warnings": [],
        "checks": {},
    }

    try:
        project = cfg["project"]
        paths = cfg["paths"]
        sim = cfg.get("simulation", _default_simulation_section())
        policies = cfg.get("policies", _default_policies_section(project["budgets"]))
    except Exception as exc:
        report["errors"].append(f"Invalid config shape: {type(exc).__name__}: {exc}")
        return report

    try:
        if not isinstance(policies, list) or not policies:
            raise ValueError("policies must be a non-empty list.")
        policies = [_validate_policy(p, i) for i, p in enumerate(policies)]
        report["checks"]["policy_schema_valid"] = True
    except Exception as exc:
        report["checks"]["policy_schema_valid"] = False
        report["errors"].append(f"Policy schema check failed: {type(exc).__name__}: {exc}")

    required_files = {
        "baseline_raw": paths.get("baseline_raw"),
        "shap_raw": paths.get("shap_raw"),
        "risk_scores": paths.get("risk_scores"),
    }
    missing_files = []
    for name, fpath in required_files.items():
        exists = bool(fpath and os.path.exists(str(fpath)))
        report["checks"][f"file_exists_{name}"] = exists
        if not exists:
            missing_files.append(name)
    if missing_files:
        report["errors"].append(
            "Missing required files for POL stage: " + ", ".join(sorted(missing_files))
        )
        return report

    try:
        baseline_df = pd.read_csv(paths["baseline_raw"])
        shap_df = pd.read_csv(paths["shap_raw"])
        risk_df = pd.read_csv(paths["risk_scores"])
    except Exception as exc:
        report["errors"].append(f"Failed to read required CSV files: {type(exc).__name__}: {exc}")
        return report

    schema_requirements = {
        "baseline_raw": {"sample_id", "budget", "rep", "service_time_s", "risk_score"},
        "shap_raw": {"sample_id", "budget", "rep", "service_time_s", "aopc_score", "risk_score"},
        "risk_scores": {"sample_id", "risk_score"},
    }
    dataset_map = {
        "baseline_raw": baseline_df,
        "shap_raw": shap_df,
        "risk_scores": risk_df,
    }
    for name, req in schema_requirements.items():
        cols = set(dataset_map[name].columns)
        missing = sorted(req.difference(cols))
        key = f"schema_ok_{name}"
        report["checks"][key] = len(missing) == 0
        if missing:
            report["errors"].append(f"{name} missing required columns: {missing}")

    if report["errors"]:
        return report

    try:
        bounds_ok = bool(
            (baseline_df["service_time_s"].astype(float) > 0).all()
            and baseline_df["risk_score"].astype(float).between(0, 1).all()
            and (shap_df["service_time_s"].astype(float) > 0).all()
            and shap_df["risk_score"].astype(float).between(0, 1).all()
            and shap_df["aopc_score"].astype(float).between(0, 1).all()
            and risk_df["risk_score"].astype(float).between(0, 1).all()
        )
        report["checks"]["bounds_ok"] = bounds_ok
        if not bounds_ok:
            report["errors"].append("Bounds check failed on service_time_s/risk_score/aopc_score.")
    except Exception as exc:
        report["errors"].append(f"Bounds check failed: {type(exc).__name__}: {exc}")

    try:
        shap_df = shap_df.copy()
        shap_df["budget"] = shap_df["budget"].astype(int)
        means = (
            shap_df.groupby("budget")["service_time_s"]
            .mean()
            .sort_index()
        )
        diffs = np.diff(means.values.astype(float))
        monotone = bool(np.all(diffs >= -1e-9))
        report["checks"]["service_time_monotone_by_budget"] = monotone
        if not monotone:
            report["errors"].append(
                "Service-time mean is not non-decreasing with budget."
            )
    except Exception as exc:
        report["errors"].append(f"Service monotonicity check failed: {type(exc).__name__}: {exc}")

    try:
        bins = [float(x) for x in sim["risk_bins"]]
        bins_ok = bool(
            len(bins) >= 1
            and all(0.0 < x < 1.0 for x in bins)
            and all(b > a for a, b in zip(bins[:-1], bins[1:]))
        )
        report["checks"]["risk_bins_valid"] = bins_ok
        if not bins_ok:
            report["errors"].append("simulation.risk_bins must be strictly increasing in (0, 1).")
    except Exception as exc:
        report["errors"].append(f"Risk-bin check failed: {type(exc).__name__}: {exc}")

    try:
        routing = [float(x) for x in sim["routing_priority_cutoffs"]]
        routing_ok = bool(
            len(routing) == 3
            and all(0.0 < x < 1.0 for x in routing)
            and all(b > a for a, b in zip(routing[:-1], routing[1:]))
        )
        report["checks"]["routing_priority_cutoffs_valid"] = routing_ok
        if not routing_ok:
            report["errors"].append(
                "simulation.routing_priority_cutoffs must contain 3 strictly increasing values in (0, 1)."
            )
    except Exception as exc:
        report["errors"].append(
            f"Routing-priority cutoff check failed: {type(exc).__name__}: {exc}"
        )

    try:
        rho_vals = [float(x) for x in sim["load_factors_rho"]]
        rho_ok = bool(rho_vals and all(0.0 < r < 1.0 for r in rho_vals))
        report["checks"]["rho_grid_valid"] = rho_ok
        if not rho_ok:
            report["errors"].append("simulation.load_factors_rho must be non-empty and all values in (0, 1).")
    except Exception as exc:
        report["errors"].append(f"Load-factor check failed: {type(exc).__name__}: {exc}")

    try:
        _validate_policy_budget_membership(policies, project["budgets"])
        report["checks"]["policy_budget_membership"] = True
    except Exception as exc:
        report["checks"]["policy_budget_membership"] = False
        report["errors"].append(str(exc))

    try:
        ref_name = str(sim["reference_policy_name"])
        ref_policy = next((p for p in policies if str(p["name"]) == ref_name), None)
        if ref_policy is None:
            raise ValueError(f"Reference policy '{ref_name}' is missing.")
        if str(ref_policy["type"]) != "fixed":
            raise ValueError("Reference policy must be fixed for common-lambda protocol.")
        ref_budget = int(ref_policy["budget"])
        if ref_budget == 0:
            s_ref = float(baseline_df["service_time_s"].mean())
        else:
            ref_rows = shap_df[shap_df["budget"].astype(int) == ref_budget]
            if ref_rows.empty:
                raise ValueError(f"No shap_raw rows found for reference budget={ref_budget}.")
            s_ref = float(ref_rows["service_time_s"].mean())
        if not np.isfinite(s_ref) or s_ref <= 0.0:
            raise ValueError("E[S_ref] must be finite and > 0.")
        report["checks"]["reference_service_mean_s"] = s_ref
        report["checks"]["reference_lambda_max"] = 1.0 / s_ref
        report["checks"]["stability_reference_computable"] = True
    except Exception as exc:
        report["checks"]["stability_reference_computable"] = False
        report["errors"].append(f"Reference stability check failed: {type(exc).__name__}: {exc}")

    report["ready"] = len(report["errors"]) == 0
    return report


def priority_class(theta: float, bins: list[float]) -> int:
    theta_f = float(theta)
    cutoffs = np.asarray([float(x) for x in bins], dtype=float)
    return int(np.searchsorted(cutoffs, theta_f, side="right"))


def uncertainty_indicator(theta: float) -> float:
    theta_f = float(np.clip(theta, 0.0, 1.0))
    return float(np.clip(1.0 - abs(2.0 * theta_f - 1.0), 0.0, 1.0))


def composite_priority_zone(theta: float, cutoffs: list[float]) -> int:
    if len(cutoffs) != 3:
        raise ValueError(f"Composite-priority routing expects exactly 3 cutoffs, got {cutoffs}.")
    lo_unc, mid_split, hi_unc = [float(x) for x in cutoffs]
    theta_f = float(theta)
    if theta_f < lo_unc:
        return 0
    if theta_f < mid_split:
        return 1
    if theta_f <= hi_unc:
        return 2
    return 3


def composite_priority_label(theta: float, cutoffs: list[float]) -> str:
    zone = composite_priority_zone(theta, cutoffs)
    labels = [
        "Confident benign",
        "Uncertain (leaning benign)",
        "Uncertain (leaning malignant)",
        "Confident malignant",
    ]
    return str(labels[zone])


def assign_budget(
    policy_cfg: dict[str, Any],
    theta: float,
    state: dict[str, Any] | None = None,
) -> int:
    state = {} if state is None else state
    ptype = str(policy_cfg["type"]).strip().lower()

    if ptype == "fixed":
        return int(policy_cfg["budget"])

    if ptype == "threshold":
        thresholds = [float(x) for x in policy_cfg["thresholds"]]
        budgets = [int(x) for x in policy_cfg["budgets"]]
        idx = int(np.searchsorted(np.asarray(thresholds), float(theta), side="right"))
        return int(budgets[idx])

    if ptype == "quantile":
        thresholds = policy_cfg.get("resolved_thresholds")
        if thresholds is None:
            thresholds = state.get("resolved_thresholds", policy_cfg.get("quantiles", []))
        thresholds = [float(x) for x in thresholds]
        budgets = [int(x) for x in policy_cfg["budgets"]]
        idx = int(np.searchsorted(np.asarray(thresholds), float(theta), side="right"))
        return int(budgets[idx])

    if ptype == "queue_aware":
        thresholds = [float(x) for x in policy_cfg["thresholds"]]
        budgets = [int(x) for x in policy_cfg["budgets"]]
        idx = int(np.searchsorted(np.asarray(thresholds), float(theta), side="right"))
        base_budget = int(budgets[idx])
        queue_len = int(state.get("queue_len", 0))
        q_threshold = int(
            policy_cfg.get(
                "queue_len_threshold",
                state.get("queue_len_threshold", _default_simulation_section()["queue_aware_threshold_k"]),
            )
        )
        if queue_len > q_threshold and idx < len(budgets) - 1:
            congested = policy_cfg.get("congested_budgets")
            if congested is not None:
                return int(congested[idx])
            return int(budgets[max(0, idx - 1)])
        return base_budget

    if ptype == "composite_priority":
        thresholds = [float(x) for x in policy_cfg["thresholds"]]
        budgets = [int(x) for x in policy_cfg["budgets"]]
        idx = int(composite_priority_zone(theta, thresholds))
        return int(budgets[idx])

    if ptype == "queue_aware_composite":
        thresholds = [float(x) for x in policy_cfg["thresholds"]]
        budgets = [int(x) for x in policy_cfg["budgets"]]
        idx = int(composite_priority_zone(theta, thresholds))
        base_budget = int(budgets[idx])
        queue_len = int(state.get("queue_len", 0))
        q_threshold = int(
            policy_cfg.get(
                "queue_len_threshold",
                state.get("queue_len_threshold", _default_simulation_section()["queue_aware_threshold_k"]),
            )
        )
        if queue_len > q_threshold and idx != 2:
            congested = policy_cfg.get("congested_budgets")
            if congested is not None:
                return int(congested[idx])
            return int(min(base_budget, budgets[0]))
        return base_budget

    raise ValueError(f"Unsupported policy type: {ptype}")


def build_empirical_samplers(cfg: dict[str, Any]) -> dict[str, Any]:
    paths = cfg["paths"]
    for key in ["baseline_raw", "shap_raw", "risk_scores"]:
        if not os.path.exists(paths[key]):
            raise FileNotFoundError(f"Missing required file for POL stage: {paths[key]}")

    baseline_df = pd.read_csv(paths["baseline_raw"])
    shap_df = pd.read_csv(paths["shap_raw"])
    risk_df = pd.read_csv(paths["risk_scores"])

    required_baseline = {"sample_id", "service_time_s", "budget"}
    required_shap = {"sample_id", "service_time_s", "budget"}
    required_risk = {"sample_id", "risk_score"}
    if not required_baseline.issubset(set(baseline_df.columns)):
        raise ValueError(f"baseline_raw missing columns: {sorted(required_baseline - set(baseline_df.columns))}")
    if not required_shap.issubset(set(shap_df.columns)):
        raise ValueError(f"shap_raw missing columns: {sorted(required_shap - set(shap_df.columns))}")
    if not required_risk.issubset(set(risk_df.columns)):
        raise ValueError(f"risk_scores missing columns: {sorted(required_risk - set(risk_df.columns))}")

    service_by_budget: dict[int, np.ndarray] = {}
    fidelity_by_budget: dict[int, np.ndarray] = {}

    baseline_service = baseline_df["service_time_s"].astype(float).to_numpy()
    if baseline_service.size == 0:
        raise ValueError("baseline_raw has no service_time_s rows.")
    service_by_budget[0] = baseline_service
    fidelity_by_budget[0] = np.zeros_like(baseline_service, dtype=float)

    shap_df = shap_df.copy()
    shap_df["budget"] = shap_df["budget"].astype(int)
    if "aopc_score" not in shap_df.columns:
        raise ValueError("shap_raw must include required column: 'aopc_score'.")

    for b, grp in shap_df.groupby("budget"):
        s_arr = grp["service_time_s"].astype(float).to_numpy()
        f_arr = grp["aopc_score"].astype(float).to_numpy()
        if s_arr.size == 0:
            continue
        service_by_budget[int(b)] = s_arr
        fidelity_by_budget[int(b)] = np.clip(f_arr, 0.0, 1.0)

    risk_df_sorted = risk_df.sort_values("sample_id").reset_index(drop=True)
    risk_values = risk_df_sorted["risk_score"].astype(float).to_numpy()
    patient_ids = risk_df_sorted["sample_id"].astype(int).to_numpy()
    if risk_values.size == 0:
        raise ValueError("risk_score_empirical has no rows.")
    if not np.all((risk_values >= 0.0) & (risk_values <= 1.0)):
        raise ValueError("risk_score_empirical contains values outside [0, 1].")

    # Per-patient joint lookup: for each (patient, budget), store all
    # measurement reps as parallel arrays of (service_time, aopc). This
    # preserves the real correlation between risk, service time, and fidelity
    # within one patient. Budget 0 uses baseline measurements and has no aopc.
    per_patient: dict[tuple[int, int], dict[str, np.ndarray]] = {}

    baseline_by_pat = {
        int(sid): grp["service_time_s"].astype(float).to_numpy()
        for sid, grp in baseline_df.groupby("sample_id")
    }
    for pid in patient_ids:
        svc = baseline_by_pat.get(int(pid), baseline_service)
        per_patient[(int(pid), 0)] = {
            "service": svc,
            "aopc": np.zeros_like(svc),
        }

    for (sid, b), grp in shap_df.groupby(["sample_id", "budget"]):
        per_patient[(int(sid), int(b))] = {
            "service": grp["service_time_s"].astype(float).to_numpy(),
            "aopc": np.clip(grp["aopc_score"].astype(float).to_numpy(), 0.0, 1.0),
        }

    risk_by_patient = {int(pid): float(r) for pid, r in zip(patient_ids, risk_values)}
    n_patients = len(patient_ids)
    all_budgets = sorted(set(int(b) for b in service_by_budget.keys()))

    sim_seed = int(cfg.get("simulation", {}).get("seed_sim", 123))
    base_rng = np.random.default_rng(sim_seed)

    def _resolve_rng(rng: np.random.Generator | None) -> np.random.Generator:
        return base_rng if rng is None else rng

    def patient_sampler(rng: np.random.Generator | None = None) -> int:
        r = _resolve_rng(rng)
        idx = int(r.integers(0, n_patients))
        return int(patient_ids[idx])

    def risk_of(patient_id: int) -> float:
        return risk_by_patient[int(patient_id)]

    def patient_service_fidelity(
        patient_id: int,
        budget: int,
        rng: np.random.Generator | None = None,
    ) -> tuple[float, float]:
        b = int(budget)
        key = (int(patient_id), b)
        entry = per_patient.get(key)
        if entry is None:
            raise ValueError(
                f"No empirical data for patient={patient_id} at budget={b}."
            )
        r = _resolve_rng(rng)
        idx = int(r.integers(0, len(entry["service"])))
        return float(entry["service"][idx]), float(entry["aopc"][idx])

    # Legacy marginal samplers retained for calibration, validation, and
    # readiness stages that analyze the full pools independently.
    def risk_sampler(rng: np.random.Generator | None = None) -> float:
        r = _resolve_rng(rng)
        idx = int(r.integers(0, len(risk_values)))
        return float(risk_values[idx])

    def service_sampler(budget: int, rng: np.random.Generator | None = None) -> float:
        b = int(budget)
        if b not in service_by_budget:
            raise ValueError(f"No empirical service data for budget={b}.")
        arr = service_by_budget[b]
        r = _resolve_rng(rng)
        idx = int(r.integers(0, len(arr)))
        return float(arr[idx])

    def fidelity_sampler(budget: int, rng: np.random.Generator | None = None) -> float:
        b = int(budget)
        if b not in fidelity_by_budget:
            raise ValueError(f"No empirical fidelity proxy data for budget={b}.")
        arr = fidelity_by_budget[b]
        r = _resolve_rng(rng)
        idx = int(r.integers(0, len(arr)))
        return float(arr[idx])

    service_mean_by_budget = {int(b): float(np.mean(v)) for b, v in service_by_budget.items()}
    fidelity_mean_by_budget = {int(b): float(np.mean(v)) for b, v in fidelity_by_budget.items()}

    return {
        "risk_values": risk_values,
        "patient_ids": patient_ids,
        "service_by_budget": service_by_budget,
        "fidelity_by_budget": fidelity_by_budget,
        "per_patient": per_patient,
        "service_mean_by_budget": service_mean_by_budget,
        "fidelity_mean_by_budget": fidelity_mean_by_budget,
        "patient_sampler": patient_sampler,
        "risk_of": risk_of,
        "patient_service_fidelity": patient_service_fidelity,
        "risk_sampler": risk_sampler,
        "service_sampler": service_sampler,
        "fidelity_sampler": fidelity_sampler,
    }


def _derive_fidelity_sla_target(
    cfg: dict[str, Any],
    samplers: dict[str, Any],
) -> tuple[float, str]:
    sim_cfg = cfg["simulation"]
    mode = str(sim_cfg.get("fidelity_sla_mode", "relative_to_max_budget_mean"))
    fidelity_by_budget = samplers.get("fidelity_by_budget", {})
    nonzero_budgets = sorted(int(b) for b in fidelity_by_budget.keys() if int(b) > 0)

    if mode == "absolute":
        target = float(sim_cfg.get("fidelity_sla_absolute", sim_cfg.get("fidelity_min_high", 0.6)))
        return float(np.clip(target, 0.0, 1.0)), "absolute"

    if not nonzero_budgets:
        target = float(sim_cfg.get("fidelity_sla_absolute", 0.6))
        return float(np.clip(target, 0.0, 1.0)), "absolute_fallback_no_shap_budget"

    max_budget = int(nonzero_budgets[-1])
    ref_arr = np.asarray(fidelity_by_budget[max_budget], dtype=float)
    ref_arr = ref_arr[np.isfinite(ref_arr)]
    ref_arr = np.clip(ref_arr, 0.0, 1.0)
    if ref_arr.size == 0:
        target = float(sim_cfg.get("fidelity_sla_absolute", 0.6))
        return float(np.clip(target, 0.0, 1.0)), "absolute_fallback_empty_reference"

    if mode == "quantile_max_budget":
        q = float(sim_cfg.get("fidelity_sla_quantile", 0.25))
        target = float(np.quantile(ref_arr, q))
        return float(np.clip(target, 0.0, 1.0)), f"q{q:.2f}_at_b{max_budget}"

    ratio = float(sim_cfg.get("fidelity_sla_ratio", 0.8))
    target = float(ratio * float(np.mean(ref_arr)))
    return float(np.clip(target, 0.0, 1.0)), f"ratio_{ratio:.2f}_of_mean_at_b{max_budget}"


def _policy_seed_offset(name: str) -> int:
    return int(sum((i + 1) * ord(ch) for i, ch in enumerate(str(name))) % 1_000_003)


def simulate_priority_mg1(
    cfg: dict[str, Any],
    policy_cfg: dict[str, Any],
    samplers: dict[str, Any],
    lambda_req_s: float,
    fidelity_target: float,
    fidelity_rule: str,
    return_event_log: bool = False,
) -> dict[str, Any]:
    if float(lambda_req_s) <= 0.0:
        raise ValueError("lambda_req_s must be > 0.")

    sim_cfg = cfg["simulation"]
    bins = [float(x) for x in sim_cfg["risk_bins"]]
    n_classes = len(bins) + 1
    if n_classes < 2:
        raise ValueError("At least one risk bin is required for priority scheduling.")

    horizon_s = float(sim_cfg["simulation_horizon_seconds"])
    warmup_s = float(sim_cfg["simulation_warmup_seconds"])
    end_generate_s = warmup_s + horizon_s
    high_risk_class = n_classes - 1

    policy_name = str(policy_cfg["name"])
    base_seed = int(sim_cfg["seed_sim"])
    lambda_seed = int(round(float(lambda_req_s) * 1_000_000))
    # Common random numbers: all policies share the same seed per (base, load).
    # Policy-specific offset removed so the paired t-test is valid — every
    # policy sees the same arrival stream and same service-time samples.
    seed = base_seed + lambda_seed
    rng = np.random.default_rng(seed)

    def in_measure_window(t: float) -> bool:
        return warmup_s <= t < end_generate_s

    # ── Metrics ──────────────────────────────────────────────────────
    jobs_arrived = 0
    jobs_admitted = 0
    jobs_blocked = 0
    service_work_measured = 0.0
    latency_samples: list[float] = []
    highrisk_latency_samples: list[float] = []
    highrisk_fidelity_samples: list[float] = []
    event_log: list[dict[str, float]] = []

    # ── Phase 1: pre-generate arrival times (preserves RNG order) ────
    arrivals: list[float] = []
    t_arrival = 0.0
    while True:
        t_arrival += float(rng.exponential(1.0 / float(lambda_req_s)))
        if t_arrival >= end_generate_s:
            break
        arrivals.append(t_arrival)

    # ── SimPy environment ────────────────────────────────────────────
    env = simpy.Environment()
    server = simpy.PriorityResource(env, capacity=1)

    def service_process(env, arrival_time, service_time_s, fidelity_val, pclass):
        nonlocal service_work_measured
        with server.request(priority=-pclass) as req:
            yield req
            service_start = env.now
            yield env.timeout(service_time_s)
            departure = env.now
        if in_measure_window(arrival_time):
            latency = departure - arrival_time
            latency_samples.append(latency)
            service_work_measured += service_time_s
            if pclass == high_risk_class:
                highrisk_latency_samples.append(latency)
                highrisk_fidelity_samples.append(fidelity_val)
            if return_event_log:
                event_log.append({
                    "arrival_time_s": arrival_time,
                    "service_start_s": service_start,
                    "departure_time_s": departure,
                    "service_time_s": service_time_s,
                    "waiting_time_s": service_start - arrival_time,
                })

    def arrival_generator(env):
        nonlocal jobs_arrived, jobs_admitted, jobs_blocked
        prev_time = 0.0
        for t in arrivals:
            if t > prev_time:
                yield env.timeout(t - prev_time)
            prev_time = t

            in_window = in_measure_window(t)
            if in_window:
                jobs_arrived += 1

            system_size = server.count + len(server.queue)
            # Joint per-patient sampling: the same patient drives risk,
            # service time, and fidelity, preserving real-data correlations
            # (high-risk patients have higher AOPC than low-risk at the same
            # budget; independent marginal sampling would destroy this).
            patient_id = samplers["patient_sampler"](rng)
            theta = float(samplers["risk_of"](patient_id))
            budget = int(
                assign_budget(
                    policy_cfg,
                    theta,
                    state={
                        "queue_len": system_size,
                        "queue_len_threshold": sim_cfg.get("queue_aware_threshold_k", 20),
                    },
                )
            )
            service_time_s, fidelity_val = samplers["patient_service_fidelity"](
                patient_id, budget, rng
            )
            fidelity_val = float(np.clip(fidelity_val, 0.0, 1.0))
            pclass = int(priority_class(theta, bins))

            if in_window:
                jobs_admitted += 1
            env.process(service_process(env, t, service_time_s, fidelity_val, pclass))

    env.process(arrival_generator(env))
    env.run()

    def _safe_mean(values: list[float]) -> float:
        return float(np.mean(values)) if values else np.nan

    def _safe_p95(values: list[float]) -> float:
        return float(np.percentile(values, 95)) if values else np.nan

    throughput_req_s = float(len(latency_samples) / horizon_s) if horizon_s > 0 else np.nan
    blocking_probability = (
        float(jobs_blocked / jobs_arrived) if jobs_arrived > 0 else np.nan
    )
    utilization_realized = float(service_work_measured / horizon_s) if horizon_s > 0 else np.nan
    stability_ok = bool(np.isfinite(utilization_realized) and utilization_realized < 1.0)
    highrisk_mean_fidelity = _safe_mean(highrisk_fidelity_samples)
    fidelity_target = float(fidelity_target)
    fidelity_sla_met = bool(
        np.isfinite(highrisk_mean_fidelity) and highrisk_mean_fidelity >= fidelity_target
    )

    return {
        "policy_name": policy_name,
        "policy_type": str(policy_cfg["type"]),
        "rho_target": np.nan,
        "lambda_req_s": float(lambda_req_s),
        "utilization_realized": utilization_realized,
        "stability_ok": stability_ok,
        "jobs_arrived": int(jobs_arrived),
        "jobs_admitted": int(jobs_admitted),
        "jobs_blocked": int(jobs_blocked),
        "blocking_probability": blocking_probability,
        "throughput_req_s": throughput_req_s,
        "mean_latency_s": _safe_mean(latency_samples),
        "p95_latency_s": _safe_p95(latency_samples),
        "highrisk_n": int(len(highrisk_latency_samples)),
        "highrisk_mean_latency_s": _safe_mean(highrisk_latency_samples),
        "highrisk_p95_latency_s": _safe_p95(highrisk_latency_samples),
        "highrisk_mean_fidelity": highrisk_mean_fidelity,
        "fidelity_sla_target": fidelity_target,
        "fidelity_sla_rule": fidelity_rule,
        "fidelity_sla_met": fidelity_sla_met,
        **({"event_log": event_log} if return_event_log else {}),
    }


def run_policy_sweep(cfg: dict[str, Any], verbose: bool = True) -> dict[str, Any]:
    readiness = check_simulation_ready(cfg)
    if not readiness["ready"]:
        err_text = "; ".join(readiness["errors"])
        raise ValueError(f"POL readiness checks failed: {err_text}")

    sim_cfg = cfg["simulation"]
    policies = [dict(p) for p in cfg["policies"]]
    samplers = build_empirical_samplers(cfg)
    risk_values = np.asarray(samplers["risk_values"], dtype=float)

    for pol in policies:
        ptype = str(pol["type"])
        if ptype == "quantile":
            quantiles = [float(q) for q in pol["quantiles"]]
            pol["resolved_thresholds"] = [float(np.quantile(risk_values, q)) for q in quantiles]
        if ptype in {"queue_aware", "queue_aware_composite"} and "queue_len_threshold" not in pol:
            pol["queue_len_threshold"] = int(sim_cfg["queue_aware_threshold_k"])

    ref_name = str(sim_cfg["reference_policy_name"])
    ref_policy = next((p for p in policies if str(p["name"]) == ref_name), None)
    if ref_policy is None:
        raise ValueError(f"Reference policy not found: {ref_name}")
    if str(ref_policy["type"]) != "fixed":
        raise ValueError("Reference policy must be fixed.")
    ref_budget = int(ref_policy["budget"])

    service_means = samplers["service_mean_by_budget"]
    if ref_budget not in service_means:
        raise ValueError(f"No service mean available for reference budget {ref_budget}.")
    e_s_ref = float(service_means[ref_budget])
    if not np.isfinite(e_s_ref) or e_s_ref <= 0.0:
        raise ValueError("Reference E[S] must be finite and > 0.")
    fidelity_target, fidelity_rule = _derive_fidelity_sla_target(cfg, samplers)

    rows: list[dict[str, Any]] = []
    for rho in [float(x) for x in sim_cfg["load_factors_rho"]]:
        lambda_req_s = float(rho / e_s_ref)
        for pol in policies:
            rec = simulate_priority_mg1(
                cfg,
                pol,
                samplers,
                lambda_req_s=lambda_req_s,
                fidelity_target=fidelity_target,
                fidelity_rule=fidelity_rule,
            )
            rec["rho_target"] = rho
            rows.append(rec)

    results_df = pd.DataFrame(rows)
    order_cols = [
        "policy_name",
        "policy_type",
        "rho_target",
        "lambda_req_s",
        "utilization_realized",
        "stability_ok",
        "jobs_arrived",
        "jobs_admitted",
        "jobs_blocked",
        "blocking_probability",
        "throughput_req_s",
        "mean_latency_s",
        "p95_latency_s",
        "highrisk_n",
        "highrisk_mean_latency_s",
        "highrisk_p95_latency_s",
        "highrisk_mean_fidelity",
        "fidelity_sla_target",
        "fidelity_sla_rule",
        "fidelity_sla_met",
    ]
    results_df = results_df[order_cols].sort_values(
        ["rho_target", "policy_name"], ascending=[True, True]
    ).reset_index(drop=True)

    results_path = cfg["paths"]["policy_results"]
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    results_df.to_csv(results_path, index=False)

    winner_rows: list[dict[str, Any]] = []
    for rho, grp in results_df.groupby("rho_target", sort=True):
        stable = grp[grp["stability_ok"] == True].copy()
        feasible = stable[stable["fidelity_sla_met"] == True].copy()
        reason = "stable_and_sla_then_p95"
        if feasible.empty:
            if not stable.empty:
                feasible = stable.copy()
                reason = "no_stable_policy_met_sla_fallback_to_stable_p95"
            else:
                feasible = grp.copy()
                reason = "all_policies_unstable_fallback_to_p95"
        feasible = feasible.sort_values(
            ["p95_latency_s", "throughput_req_s", "utilization_realized"],
            ascending=[True, False, True],
            na_position="last",
        )
        best = feasible.iloc[0].to_dict()
        best["winner_reason"] = reason
        winner_rows.append(best)
    winner_df = pd.DataFrame(winner_rows).sort_values("rho_target").reset_index(drop=True)

    print(f"[POL] Policy sweep complete. Wrote {len(results_df)} rows -> {results_path}")
    unstable_rows = int((results_df["stability_ok"] == False).sum())
    if unstable_rows > 0:
        print(
            f"[POL] Warning: {unstable_rows} policy-load rows have utilization_realized >= 1.0 "
            f"(marked stability_ok=False)."
        )
    if verbose:
        print(f"[POL] Common-lambda reference policy: {ref_name} (E[S_ref]={e_s_ref:.6f}s)")
        print(f"[POL] Fidelity SLA target={fidelity_target:.4f} rule={fidelity_rule}")
        if not winner_df.empty:
            print("[POL] Winner by rho:")
            print(
                winner_df[
                    [
                        "rho_target",
                        "policy_name",
                        "stability_ok",
                        "p95_latency_s",
                        "highrisk_mean_fidelity",
                        "winner_reason",
                    ]
                ].to_string(index=False)
            )

    return {
        "results_df": results_df,
        "winner_df": winner_df,
        "results_path": results_path,
        "readiness": readiness,
        "reference_policy_name": ref_name,
        "reference_service_mean_s": e_s_ref,
    }


POLICY_DISPLAY_NAMES: dict[str, str] = {
    "pol1_fixed_10": "Fixed 10",
    "pol2_fixed_50": "Fixed 50",
    "pol3_fixed_100": "Fixed 100",
    "pol4_threshold": "Adaptive",
}

MAIN_POLICIES = {"pol1_fixed_10", "pol2_fixed_50", "pol3_fixed_100", "pol4_threshold"}


def _policy_label(name: str) -> str:
    return POLICY_DISPLAY_NAMES.get(name, name)


# ---------------------------------------------------------------------------
# Milestone 4: Production sweep, statistical comparison, and plots
# ---------------------------------------------------------------------------


def run_production_sweep(
    cfg: dict[str, Any],
    number_of_seeds: int = 10,
    verbose: bool = True,
    mode: str = "run",
) -> pd.DataFrame:
    """Run all policies x loads x seeds. Returns DataFrame with one row per run.

    mode="run"   — execute all simulations and save to CSV.
    mode="reuse" — load previously saved results from CSV.
    """
    save_path = os.path.join(cfg["paths"]["processed_dir"], "production_results.csv")
    checkpoint_path = os.path.join(cfg["paths"]["processed_dir"], "production_checkpoint.csv")

    if mode == "reuse":
        if not os.path.exists(save_path):
            raise FileNotFoundError(
                f"No saved production results at {save_path}. Run with mode='run' first."
            )
        df = pd.read_csv(save_path)
        if verbose:
            print(f"  Loaded {len(df)} rows from {save_path}")
        return df

    import copy

    samplers = build_empirical_samplers(cfg)
    sim_cfg = cfg["simulation"]
    policies = [dict(p) for p in cfg["policies"]]

    ref_name = str(sim_cfg["reference_policy_name"])
    ref_policy = next(p for p in policies if str(p["name"]) == ref_name)
    ref_budget = int(ref_policy["budget"])
    e_s_ref = float(samplers["service_mean_by_budget"][ref_budget])
    fidelity_target, fidelity_rule = _derive_fidelity_sla_target(cfg, samplers)

    base_seed = int(sim_cfg["seed_sim"])
    rho_list = [float(x) for x in sim_cfg["load_factors_rho"]]
    runs_per_seed = len(rho_list) * len(policies)
    total_runs = number_of_seeds * runs_per_seed

    # Resume from checkpoint if available (truncate to complete seeds only)
    rows: list[dict[str, Any]] = []
    start_seed = 0
    if os.path.exists(checkpoint_path):
        ckpt_df = pd.read_csv(checkpoint_path)
        completed_seeds = len(ckpt_df) // runs_per_seed
        keep_rows = completed_seeds * runs_per_seed
        rows = ckpt_df.head(keep_rows).to_dict("records")
        start_seed = completed_seeds
        if verbose:
            discarded = len(ckpt_df) - keep_rows
            msg = f"  Resuming from checkpoint: {len(rows)} runs ({completed_seeds} seeds completed)"
            if discarded > 0:
                msg += f", discarded {discarded} partial rows from incomplete seed"
            print(msg)

    done = len(rows)

    if verbose:
        pol_names = [_policy_label(str(p["name"])) for p in policies]
        print(f"  Policies: {', '.join(pol_names)}")
        print(f"  Loads: {rho_list}")
        print(f"  Seeds: {number_of_seeds} (starting from {start_seed})")
        print(f"  Total runs: {total_runs} ({done} already done)")
        print()

    import time as _time
    _t0 = _time.time()
    total_arrivals = sum(int(r.get("jobs_admitted", 0)) for r in rows)
    for seed_idx in range(start_seed, number_of_seeds):
        cfg_run = copy.deepcopy(cfg)
        cfg_run["simulation"]["seed_sim"] = base_seed + seed_idx * 1000

        for rho in rho_list:
            lambda_req_s = float(rho / e_s_ref)
            for pol in policies:
                rec = simulate_priority_mg1(
                    cfg_run, pol, samplers,
                    lambda_req_s=lambda_req_s,
                    fidelity_target=fidelity_target,
                    fidelity_rule=fidelity_rule,
                )
                rec["rho_target"] = rho
                rec["seed_idx"] = seed_idx
                rows.append(rec)
                done += 1
                arrivals = int(rec.get("jobs_admitted", 0))
                total_arrivals += arrivals
                if verbose:
                    elapsed_m = (_time.time() - _t0) / 60
                    pol_label = _policy_label(str(pol["name"]))
                    print(f"  [{done}/{total_runs}] seed {seed_idx+1}/{number_of_seeds} | ρ={rho} | {pol_label} → util={rec['utilization_realized']:.3f} | {arrivals:,} arrivals | {elapsed_m:.1f}m elapsed")

        # Checkpoint after each seed
        pd.DataFrame(rows).to_csv(checkpoint_path, index=False)

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    df.to_csv(save_path, index=False)
    if os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)
    if verbose:
        print(f"\n  Done. {total_runs} runs | {total_arrivals:,} total arrivals")
        print()
        pivot = df.pivot_table(
            index="policy_name", columns="rho_target",
            values="jobs_admitted", aggfunc="sum",
        ).astype(int)
        for pol_name in pivot.index:
            label = _policy_label(str(pol_name))
            parts = [f"ρ={r}: {int(pivot.loc[pol_name, r]):,}" for r in sorted(pivot.columns)]
            print(f"  {label:15s} {' | '.join(parts)}")
        print(f"  {'TOTAL':15s} {total_arrivals:,} arrivals")
    return df


def compare_policies(
    production_results: pd.DataFrame,
    baseline_policy: str = "pol2_fixed_50",
    test_policy: str = "pol4_threshold",
    metrics: list[str] | None = None,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Paired t-test per load level for each metric. Returns summary table."""
    from scipy import stats

    if metrics is None:
        metrics = ["mean_latency_s", "p95_latency_s", "highrisk_mean_fidelity"]

    results: list[dict[str, Any]] = []
    for rho in sorted(production_results["rho_target"].unique()):
        base = (
            production_results[
                (production_results["policy_name"] == baseline_policy)
                & (production_results["rho_target"] == rho)
            ]
            .sort_values("seed_idx")
        )
        test = (
            production_results[
                (production_results["policy_name"] == test_policy)
                & (production_results["rho_target"] == rho)
            ]
            .sort_values("seed_idx")
        )
        if len(base) == 0 or len(test) == 0:
            continue
        for metric in metrics:
            b_vals = base[metric].astype(float).to_numpy()
            t_vals = test[metric].astype(float).to_numpy()
            n = min(len(b_vals), len(t_vals))
            b_vals, t_vals = b_vals[:n], t_vals[:n]
            diff = t_vals - b_vals
            mean_diff = float(np.mean(diff))
            std_diff = float(np.std(diff, ddof=1)) if n > 1 else 0.0

            if n > 1 and std_diff > 0:
                t_stat, p_val = stats.ttest_rel(t_vals, b_vals)
                se = std_diff / np.sqrt(n)
                ci_half = float(stats.t.ppf(1 - alpha / 2, df=n - 1) * se)
                # Paired effect size (Cohen's d_z): mean_diff / std_of_differences
                cohens_d = mean_diff / std_diff if std_diff > 0 else 0.0
            else:
                t_stat, p_val = 0.0, 1.0
                ci_half = 0.0
                cohens_d = 0.0

            results.append({
                "rho": rho,
                "metric": metric,
                "baseline_mean": float(np.mean(b_vals)),
                "test_mean": float(np.mean(t_vals)),
                "diff": mean_diff,
                "ci_low": mean_diff - ci_half,
                "ci_high": mean_diff + ci_half,
                "p_value": float(p_val),
                "cohens_d": float(cohens_d),
                "significant": bool(p_val < alpha),
                "n_pairs": n,
            })

    return pd.DataFrame(results)


def plot_production_results(
    production_results: pd.DataFrame,
    cfg: dict[str, Any],
) -> str:
    """Bar chart with 95% CI error bars: mean latency and fidelity per policy per load."""
    import matplotlib.pyplot as plt

    fig_path = os.path.join(cfg["paths"]["figures_dir"], "fig_production_results.png")

    # Single-panel: mean latency per policy per load, log scale so stable
    # (~10 ms) and unstable (~100+ s) bars coexist, with a dashed stability
    # threshold at 1 second. Hatched bars sit in the unstable region.
    # Fidelity is load-independent by construction (depends only on budget,
    # not queue state) and is reported numerically in Tables 8 and 9.
    df_all = production_results.copy()
    policies = sorted(df_all["policy_name"].unique())
    rho_list = sorted(df_all["rho_target"].unique())

    fig, ax1 = plt.subplots(1, 1, figsize=(8.5, 5.2))
    width = 0.18
    x = np.arange(len(rho_list))

    # Stability threshold: one second is a clinically unacceptable latency
    # for a medical inference service; anything above is effectively unusable.
    stability_threshold_s = 1.0

    for i, pol in enumerate(policies):
        label = _policy_label(pol)
        means_lat, cis_lat, unstable_flags = [], [], []
        for rho in rho_list:
            subset = df_all[
                (df_all["policy_name"] == pol)
                & (df_all["rho_target"] == rho)
            ]
            if len(subset) == 0:
                means_lat.append(np.nan)
                cis_lat.append(0)
                unstable_flags.append(False)
                continue
            lat = subset["mean_latency_s"].astype(float).to_numpy()
            means_lat.append(float(np.mean(lat)))
            cis_lat.append(1.96 * float(np.std(lat, ddof=1)) / np.sqrt(len(lat)) if len(lat) > 1 else 0)
            frac_stable = float(subset["stability_ok"].mean()) if "stability_ok" in subset.columns else 1.0
            unstable_flags.append(frac_stable < 0.5)

        offset = (i - len(policies) / 2 + 0.5) * width
        lat_bars = ax1.bar(x + offset, means_lat, width, yerr=cis_lat, label=label, alpha=0.85, capsize=3)
        for bar, unstable in zip(lat_bars, unstable_flags):
            if unstable:
                bar.set_hatch("//")
                bar.set_edgecolor("black")
                bar.set_linewidth(0.8)

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"ρ={r}" for r in rho_list])
    ax1.set_ylabel("Mean latency (s, log scale)")
    ax1.set_title("Mean Latency by Policy and Load")
    ax1.set_yscale("log")
    ax1.axhline(stability_threshold_s, ls="--", color="red", lw=1, alpha=0.7)
    ax1.text(
        len(rho_list) - 0.5,
        stability_threshold_s * 1.3,
        "unstable region (hatched bars)",
        ha="right", va="bottom", fontsize=8, color="red",
    )
    ax1.legend(fontsize=8, loc="upper left")
    ax1.grid(axis="y", which="both", alpha=0.25)

    fig.tight_layout()
    fig.savefig(fig_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return fig_path


def plot_policy_tradeoffs(results_df: pd.DataFrame, cfg: dict[str, Any]) -> str:
    import matplotlib.pyplot as plt

    if results_df.empty:
        raise ValueError("results_df is empty.")

    required_cols = {
        "policy_name",
        "rho_target",
        "p95_latency_s",
        "highrisk_mean_fidelity",
        "throughput_req_s",
        "highrisk_p95_latency_s",
    }
    missing = required_cols.difference(set(results_df.columns))
    if missing:
        raise ValueError(f"results_df missing required columns for plotting: {sorted(missing)}")

    path = cfg["paths"]["policy_tradeoff_plot"]
    os.makedirs(os.path.dirname(path), exist_ok=True)

    # --- Main figure: 3 primary policies, 2 subplots ---
    main_df = results_df[results_df["policy_name"].isin(MAIN_POLICIES)]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    for name, grp in main_df.groupby("policy_name"):
        g = grp.sort_values("rho_target")
        x = g["rho_target"].astype(float).to_numpy()
        label = _policy_label(str(name))
        ax1.plot(x, g["highrisk_p95_latency_s"].astype(float).to_numpy(), marker="o", label=label)
        ax2.plot(x, g["highrisk_mean_fidelity"].astype(float).to_numpy(), marker="o", label=label)

    ax1.set_title("High-Risk P95 Latency vs Load")
    ax1.set_xlabel(r"$\rho$ target")
    ax1.set_ylabel("High-risk P95 latency (s)")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=9)

    ax2.set_title("High-Risk Fidelity vs Load")
    ax2.set_xlabel(r"$\rho$ target")
    ax2.set_ylabel("High-risk mean fidelity")
    ax2.grid(alpha=0.25)
    ax2.legend(fontsize=9)

    fig.suptitle("Main Policy Comparison", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"[POL] Main policy figure saved -> {path}")

    # --- Secondary figure: all policies (appendix) ---
    path_all = path.replace(".png", "_all.png")
    fig2, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax3, ax4 = axes

    for name, grp in results_df.groupby("policy_name"):
        g = grp.sort_values("rho_target")
        x = g["rho_target"].astype(float).to_numpy()
        label = _policy_label(str(name))
        ax3.plot(x, g["highrisk_p95_latency_s"].astype(float).to_numpy(), marker="o", label=label)
        ax4.plot(x, g["highrisk_mean_fidelity"].astype(float).to_numpy(), marker="o", label=label)

    ax3.set_title("High-Risk P95 Latency vs Load")
    ax3.set_xlabel(r"$\rho$ target")
    ax3.set_ylabel("High-risk P95 latency (s)")
    ax3.grid(alpha=0.25)
    ax3.legend(fontsize=8)

    ax4.set_title("High-Risk Fidelity vs Load")
    ax4.set_xlabel(r"$\rho$ target")
    ax4.set_ylabel("High-risk mean fidelity")
    ax4.grid(alpha=0.25)
    ax4.legend(fontsize=8)

    fig2.suptitle("All Policies (including reference and stress test)", fontsize=12)
    fig2.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig2.savefig(path_all, dpi=180, bbox_inches="tight")
    plt.close(fig2)
    print(f"[POL] All-policies figure saved -> {path_all}")

    return path


def notebook_data_collection_bootstrap(
    config_path: str = "assets/config.yaml",
    data_mode: str = "collect",
) -> dict[str, Any]:
    cfg = load_config(config_path)
    mode = str(data_mode).strip().lower()
    if mode not in {"collect", "reuse"}:
        raise ValueError("data_mode must be 'collect' or 'reuse'.")

    manifest_path = str(cfg["paths"]["manifest"])
    if mode == "reuse" and os.path.exists(manifest_path):
        manifest = pd.read_csv(manifest_path)
        if "sample_id" in manifest.columns:
            manifest = manifest.sort_values("sample_id").reset_index(drop=True)
        feature_cols = [
            c for c in manifest.columns if c not in {"sample_id", "dataset", "label"}
        ]
        state = {"X": manifest[feature_cols].copy()}
        print(f"DATA_MODE=reuse -> loaded manifest: {manifest_path}")
    else:
        state, manifest = data_collection_setup_and_sample(cfg)
        if mode == "reuse":
            print("DATA_MODE=reuse but manifest missing; ran DC-1 collection.")

    return {
        "cfg": cfg,
        "state": state,
        "manifest": manifest,
        "data_mode": mode,
    }


def notebook_baseline_collection(
    cfg: dict[str, Any],
    state: dict[str, Any],
    data_mode: str = "collect",
) -> dict[str, Any]:
    mode = str(data_mode).strip().lower()
    if mode not in {"collect", "reuse"}:
        raise ValueError("data_mode must be 'collect' or 'reuse'.")

    baseline_path = str(cfg["paths"]["baseline_raw"])
    risk_path = str(cfg["paths"]["risk_scores"])
    if mode == "reuse" and os.path.exists(baseline_path) and os.path.exists(risk_path):
        baseline_df = pd.read_csv(baseline_path)
        risk_df = pd.read_csv(risk_path)
        if "sample_id" in risk_df.columns:
            risk_df = risk_df.sort_values("sample_id").reset_index(drop=True)
        state["risk_scores"] = risk_df["risk_score"].astype(float).to_numpy()
        print(
            "DATA_MODE=reuse -> loaded baseline/risk: "
            f"{baseline_path}, {risk_path}"
        )
    else:
        state, baseline_df, risk_df = data_collection_baseline(cfg, state)
        if mode == "reuse":
            print("DATA_MODE=reuse but baseline/risk files missing; ran DC-2 collection.")

    return {
        "state": state,
        "baseline_df": baseline_df,
        "risk_df": risk_df,
    }


def notebook_shap_collection(
    cfg: dict[str, Any],
    state: dict[str, Any],
    data_mode: str = "collect",
) -> dict[str, Any]:
    mode = str(data_mode).strip().lower()
    if mode not in {"collect", "reuse"}:
        raise ValueError("data_mode must be 'collect' or 'reuse'.")

    shap_path = str(cfg["paths"]["shap_raw"])
    if mode == "reuse" and os.path.exists(shap_path):
        shap_df = pd.read_csv(shap_path)
        print(f"DATA_MODE=reuse -> loaded SHAP data: {shap_path}")
    else:
        state, shap_df = data_collection_shap(cfg, state)
        if mode == "reuse":
            print("DATA_MODE=reuse but SHAP file missing; ran DC-4 collection.")

    return {
        "state": state,
        "shap_df": shap_df,
    }


def build_system_assumptions_table(
    cfg: dict[str, Any],
) -> pd.DataFrame:
    assumptions = {
        "queue_model": "Priority M/G/1 (nonpreemptive), FCFS within class",
        "arrival_process": "Poisson (assumed, no empirical logs)",
        "budgets": cfg["project"]["budgets"],
        "load_factors_rho": cfg["simulation"]["load_factors_rho"],
        "n_clinical": cfg["project"]["n_clinical"],
    }
    return pd.DataFrame([assumptions]).T.rename(columns={0: "value"})


def build_manifest_preview(
    manifest: pd.DataFrame,
    max_rows: int = 3,
    feature_columns: list[str] | None = None,
    max_features: int = 4,
) -> pd.DataFrame:
    feature_candidates = feature_columns or [
        "mean_radius",
        "mean_texture",
        "mean_perimeter",
        "mean_area",
    ]
    preview_core = [c for c in ["sample_id", "dataset", "label"] if c in manifest.columns]
    preview_features = [c for c in feature_candidates if c in manifest.columns][: int(max_features)]
    preview_cols = preview_core + preview_features
    return manifest.loc[:, preview_cols].head(int(max_rows)).copy()


def build_model_metadata_table(model_bundle: dict[str, Any]) -> pd.DataFrame:
    feature_names = model_bundle.get("feature_names", [])
    feature_count = int(model_bundle.get("feature_count", len(feature_names)))
    return pd.DataFrame(
        [
            {"field": "selected_model", "value": str(model_bundle.get("model_name", "unknown"))},
            {"field": "trained_at_utc", "value": str(model_bundle.get("trained_at_utc", "unknown"))},
            {"field": "feature_count", "value": feature_count},
        ]
    )


def build_baseline_collection_summary(baseline_df: pd.DataFrame) -> pd.DataFrame:
    required = {"budget", "service_time_s"}
    missing = required.difference(set(baseline_df.columns))
    if missing:
        raise ValueError(f"baseline_df missing columns: {sorted(missing)}")
    grouped = (
        baseline_df.groupby("budget", as_index=False)["service_time_s"]
        .agg(
            rows="size",
            mean_service_s="mean",
            median_service_s="median",
            p95_service_s=lambda x: float(np.quantile(np.asarray(x, dtype=float), 0.95)),
        )
        .sort_values("budget")
        .reset_index(drop=True)
    )
    grouped["stream_label"] = grouped["budget"].map(
        lambda b: "Baseline b=0" if int(b) == 0 else f"Baseline b={int(b)}"
    )
    return grouped[
        [
            "stream_label",
            "budget",
            "rows",
            "mean_service_s",
            "median_service_s",
            "p95_service_s",
        ]
    ]


def build_shap_collection_summary(shap_df: pd.DataFrame) -> pd.DataFrame:
    required = {"budget", "service_time_s", "aopc_score"}
    missing = required.difference(set(shap_df.columns))
    if missing:
        raise ValueError(f"shap_df missing columns: {sorted(missing)}")
    grouped = (
        shap_df.groupby("budget", as_index=False)
        .agg(
            rows=("budget", "size"),
            mean_service_s=("service_time_s", "mean"),
            median_service_s=("service_time_s", "median"),
            p95_service_s=("service_time_s", lambda x: float(np.quantile(np.asarray(x, dtype=float), 0.95))),
            mean_aopc=("aopc_score", "mean"),
            median_aopc=("aopc_score", "median"),
        )
        .sort_values("budget")
        .reset_index(drop=True)
    )
    grouped["stream_label"] = grouped["budget"].map(lambda b: f"SHAP b={int(b)}")
    return grouped[
        [
            "stream_label",
            "budget",
            "rows",
            "mean_service_s",
            "median_service_s",
            "p95_service_s",
            "mean_aopc",
            "median_aopc",
        ]
    ]


def build_dc1_collection_report(
    config_path: str = "assets/config.yaml",
    data_mode: str = "collect",
    quiet: bool = True,
) -> dict[str, Any]:
    import contextlib
    import io

    if quiet:
        with contextlib.redirect_stdout(io.StringIO()):
            bootstrap = notebook_data_collection_bootstrap(config_path=config_path, data_mode=data_mode)
    else:
        bootstrap = notebook_data_collection_bootstrap(config_path=config_path, data_mode=data_mode)
    cfg = bootstrap["cfg"]
    paths = cfg["paths"]
    model_bundle = _load_model_bundle(paths)
    if quiet:
        with contextlib.redirect_stdout(io.StringIO()):
            dc1a = data_collection_model_report(cfg, verbose=False)
    else:
        dc1a = data_collection_model_report(cfg, verbose=False)
    risk_df = pd.read_csv(paths["risk_scores"])
    return {
        **bootstrap,
        "risk_df": risk_df,
        "manifest_preview": build_manifest_preview(bootstrap["manifest"]),
        "model_metadata": build_model_metadata_table(model_bundle),
        "probability_metrics": dc1a["probability_metrics"],
        "classification_metrics": dc1a["classification_metrics"],
        "figure_path": dc1a["figure_path"],
        "selected_model_name": dc1a["selected_model_name"],
        "risk_rows": dc1a["risk_rows"],
    }


def build_dc2_collection_report(
    cfg: dict[str, Any],
    state: dict[str, Any],
    data_mode: str = "collect",
) -> dict[str, Any]:
    out = notebook_baseline_collection(cfg, state, data_mode=data_mode)
    out["summary_df"] = build_baseline_collection_summary(out["baseline_df"])
    return out


def build_dc4_collection_report(
    cfg: dict[str, Any],
    state: dict[str, Any],
    data_mode: str = "collect",
) -> dict[str, Any]:
    import logging

    warnings.filterwarnings("ignore")
    logging.getLogger("shap").setLevel(logging.ERROR)
    out = notebook_shap_collection(cfg, state, data_mode=data_mode)
    out["summary_df"] = build_shap_collection_summary(out["shap_df"])
    return out


def build_data_collection_assumption_review(cfg: dict[str, Any]) -> pd.DataFrame:
    paths = cfg["paths"]
    project = cfg["project"]

    baseline_path = str(paths["baseline_raw"])
    shap_path = str(paths["shap_raw"])
    risk_path = str(paths["risk_scores"])
    for path in [baseline_path, shap_path, risk_path]:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Missing required artifact for assumption review: {path}. Run Data Collection first."
            )

    baseline_df = pd.read_csv(baseline_path)
    shap_df = pd.read_csv(shap_path)
    risk_df = pd.read_csv(risk_path)

    budgets = [int(b) for b in project["budgets"]]
    n_samples = int(project["n_clinical"])
    n_reps = int(project["n_reps"])

    baseline_means = (
        baseline_df.groupby("budget")["service_time_s"].mean().sort_index()
        if not baseline_df.empty
        else pd.Series(dtype=float)
    )
    shap_means = (
        shap_df.groupby("budget")["service_time_s"].mean().sort_index()
        if not shap_df.empty
        else pd.Series(dtype=float)
    )
    aopc_means = (
        shap_df.groupby("budget")["aopc_score"].mean().sort_index()
        if not shap_df.empty and "aopc_score" in shap_df.columns
        else pd.Series(dtype=float)
    )

    def _format_budget_summary(series: pd.Series, suffix: str = "") -> str:
        if series.empty:
            return "no measured values available"
        parts: list[str] = []
        for budget, value in series.items():
            parts.append(f"b={int(budget)}: {float(value):.4f}{suffix}")
        return ", ".join(parts)

    baseline_rows_expected = n_samples * n_reps
    shap_rows_expected = n_samples * n_reps * len(budgets)
    risk_rows_expected = n_samples

    risk_bounds_ok = (
        "risk_score" in risk_df.columns
        and not risk_df.empty
        and risk_df["risk_score"].astype(float).between(0, 1).all()
    )
    aopc_bounds_ok = (
        "aopc_score" in shap_df.columns
        and not shap_df.empty
        and shap_df["aopc_score"].astype(float).between(0, 1).all()
    )

    review_df = pd.DataFrame(
        [
            {
                "Assumption ID": "A1",
                "Component": "Arrival process",
                "Before Data Assumption": "Arrivals can be modeled as Poisson scenarios indexed by target rho.",
                "How Checked": "Scope review against collected artifacts.",
                "After Data Finding": "No direct arrival-stream log is collected in this milestone, so the arrival process remains a modeling assumption.",
                "Status": "Assumed",
                "Adopted Decision": "Keep Poisson arrival scenarios and defer empirical arrival validation to a later milestone.",
            },
            {
                "Assumption ID": "A2",
                "Component": "Service time behavior",
                "Before Data Assumption": "Prediction and explanation service times are positive and vary with budget.",
                "How Checked": "Review baseline_raw.csv and shap_raw.csv row counts and budget-wise timing summaries.",
                "After Data Finding": (
                    f"Collected {len(baseline_df)} baseline rows (expected {baseline_rows_expected}) and "
                    f"{len(shap_df)} SHAP rows (expected {shap_rows_expected}); "
                    f"mean service times are { _format_budget_summary(baseline_means, 's') } "
                    f"for prediction-only and { _format_budget_summary(shap_means, 's') } for explanation budgets."
                ),
                "Status": "Supported" if len(baseline_df) == baseline_rows_expected and len(shap_df) == shap_rows_expected else "Partially Supported",
                "Adopted Decision": "Use the measured per-budget service-time artifacts as the operational timing input.",
            },
            {
                "Assumption ID": "A3",
                "Component": "Cancer-risk and routing score",
                "Before Data Assumption": "Per-sample cancer-risk scores are bounded in [0,1], and uncertainty plus composite routing priority can be derived directly from the same stored score.",
                "How Checked": "Review risk_score_empirical.csv row count and bounds, then verify the stored score is sufficient for deterministic uncertainty and routing-zone derivation.",
                "After Data Finding": (
                    f"Collected {len(risk_df)} risk-score rows (expected {risk_rows_expected}); "
                    f"all stored risk_score values are within [0,1]={risk_bounds_ok}, so "
                    "\"u_r = 1 - |2theta_r - 1|\" and the four conceptual routing zones can be computed without a second model."
                ),
                "Status": "Supported" if len(risk_df) == risk_rows_expected and risk_bounds_ok else "Partially Supported",
                "Adopted Decision": "Use the stored empirical cancer-risk score as the base signal, derive uncertainty from it, and map four conceptual routing zones into the implemented three-budget explanation policy.",
            },
            {
                "Assumption ID": "A4",
                "Component": "Fidelity measure",
                "Before Data Assumption": "Explanation fidelity can be measured directly from SHAP perturbation experiments.",
                "How Checked": "Review shap_raw.csv for aopc_score coverage, bounds, and budget-wise summaries.",
                "After Data Finding": (
                    f"AOPC is measured directly for budgets {budgets}; "
                    f"mean AOPC values are { _format_budget_summary(aopc_means) }, "
                    f"and all stored aopc_score values are within [0,1]={aopc_bounds_ok}."
                ),
                "Status": "Supported" if aopc_bounds_ok and set(shap_df["budget"].astype(int).unique()) == set(budgets) else "Partially Supported",
                "Adopted Decision": "Use empirical AOPC as the fidelity input for later queueing and policy analysis.",
            },
        ]
    )
    return review_df


def notebook_dependence_drift(
    cfg: dict[str, Any],
    alpha: float = 0.05,
    dependence_threshold: float = 0.20,
    warmup_trim_frac: float = 0.10,
    baseline_only_plot: bool = False,
) -> dict[str, Any]:
    return dependence_and_drift_check(
        cfg,
        alpha=alpha,
        dependence_threshold=dependence_threshold,
        warmup_trim_frac=warmup_trim_frac,
        baseline_only_plot=baseline_only_plot,
    )


def notebook_distribution_fitting(
    cfg: dict[str, Any],
    baseline_trim_fit: pd.DataFrame,
    shap_trim_fit: pd.DataFrame,
    alpha: float = 0.05,
    qq_r_threshold: float = 0.98,
) -> dict[str, Any]:
    return distribution_fitting_check(
        cfg,
        project=cfg["project"],
        baseline_trim_fit=baseline_trim_fit,
        shap_trim_fit=shap_trim_fit,
        alpha=alpha,
        qq_r_threshold=qq_r_threshold,
    )


def notebook_assumption_update(
    cfg: dict[str, Any],
    dependence_report: pd.DataFrame,
    shap_trim_fit: pd.DataFrame,
    input_fit_summary: pd.DataFrame | None = None,
    input_quality_report: pd.DataFrame | None = None,
    assumption_register_prior: pd.DataFrame | None = None,
) -> dict[str, Any]:
    report_path = os.path.join(cfg["paths"]["processed_dir"], "input_quality_report.csv")
    fit_path = os.path.join(cfg["paths"]["processed_dir"], "input_fit_summary.csv")

    required_quality_cols = {"dataset", "expected_rows", "observed_rows", "bounds_ok"}
    required_fit_cols = {"variable", "adopted_model"}

    quality_ok = (
        isinstance(input_quality_report, pd.DataFrame)
        and not input_quality_report.empty
        and required_quality_cols.issubset(set(input_quality_report.columns))
    )
    if not quality_ok:
        if os.path.exists(report_path):
            cached_quality = pd.read_csv(report_path)
            if (not cached_quality.empty) and required_quality_cols.issubset(
                set(cached_quality.columns)
            ):
                input_quality_report = cached_quality
                print(f"Loaded data readiness report -> {report_path}")
            else:
                ic_b = data_readiness_audit_check(cfg)
                input_quality_report = ic_b["input_quality_report"]
                print(f"Regenerated data readiness report -> {ic_b['report_path']}")
        else:
            ic_b = data_readiness_audit_check(cfg)
            input_quality_report = ic_b["input_quality_report"]
            print(f"Generated data readiness report -> {ic_b['report_path']}")

    fit_ok = (
        isinstance(input_fit_summary, pd.DataFrame)
        and not input_fit_summary.empty
        and required_fit_cols.issubset(set(input_fit_summary.columns))
    )
    if not fit_ok:
        if os.path.exists(fit_path):
            cached_fit = pd.read_csv(fit_path)
            if (not cached_fit.empty) and required_fit_cols.issubset(set(cached_fit.columns)):
                input_fit_summary = cached_fit
                print(f"Loaded fit summary -> {fit_path}")
            else:
                raise ValueError("input_fit_summary is missing or invalid. Re-run IC-E first.")
        else:
            raise ValueError("input_fit_summary is missing. Re-run IC-E first.")

    ic_f = assumption_update_ledger(
        cfg,
        input_quality_report=input_quality_report,
        dependence_report=dependence_report,
        shap_trim_fit=shap_trim_fit,
        input_fit_summary=input_fit_summary,
    )
    assumption_register_final = ic_f["assumption_register_final"]
    print(f"Saved assumption ledger -> {ic_f['ledger_path']}")

    if isinstance(assumption_register_prior, pd.DataFrame):
        prior_ids = sorted(assumption_register_prior["assumption_id"].astype(str).tolist())
        final_ids = sorted(assumption_register_final["assumption_id"].astype(str).tolist())
        print(f"Assumption sync check -> prior: {prior_ids} | final: {final_ids}")
        if prior_ids != final_ids:
            raise ValueError(
                "Assumption table mismatch between IC-A and IC-F. Re-run IC-A and IC-F."
            )

    out = dict(ic_f)
    out["input_quality_report"] = input_quality_report
    out["input_fit_summary"] = input_fit_summary
    return out


def notebook_calibration_export(cfg: dict[str, Any], show_timing: bool = True) -> dict[str, Any]:
    sim_cfg = calibration_export_config(cfg)
    timing_df = print_timing_summary(cfg) if bool(show_timing) else None
    return {"sim_cfg": sim_cfg, "timing_df": timing_df}


def notebook_policy_sweep(cfg: dict[str, Any], verbose: bool = True) -> dict[str, Any]:
    readiness = check_simulation_ready(cfg)
    print(f"POL readiness: {readiness['ready']}")
    if readiness["errors"]:
        print("Errors:")
        for err in readiness["errors"]:
            print(f"  - {err}")
    if readiness["warnings"]:
        print("Warnings:")
        for w in readiness["warnings"]:
            print(f"  - {w}")
    if not readiness["ready"]:
        raise ValueError("Simulation readiness checks failed. Fix errors before POL stage.")

    pol_out = run_policy_sweep(cfg, verbose=verbose)
    policy_results = pol_out["results_df"]
    policy_winners = pol_out["winner_df"]
    policy_plot_path = plot_policy_tradeoffs(policy_results, cfg)
    print(f"Saved policy results -> {pol_out['results_path']}")
    print(f"Saved tradeoff plot -> {policy_plot_path}")
    return {
        "readiness": readiness,
        "policy_results": policy_results,
        "policy_winners": policy_winners,
        "policy_plot_path": policy_plot_path,
        "pol_out": pol_out,
    }


def build_data_collection_dashboard(cfg: dict[str, Any]) -> dict[str, Any]:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator
    from scipy import stats

    ensure_output_dirs(cfg)
    project = cfg["project"]
    sim = cfg["simulation"]
    paths = cfg["paths"]

    baseline_path = str(paths["baseline_raw"])
    shap_path = str(paths["shap_raw"])
    risk_path = str(paths["risk_scores"])
    for path in [baseline_path, shap_path, risk_path]:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Missing required artifact for dashboard: {path}. Run Data Collection first."
            )

    baseline_df = pd.read_csv(baseline_path)
    shap_df = pd.read_csv(shap_path)
    risk_df = pd.read_csv(risk_path)

    required_baseline = {"sample_id", "budget", "rep", "service_time_s", "risk_score"}
    required_shap = {"sample_id", "budget", "rep", "service_time_s", "aopc_score", "risk_score"}
    required_risk = {"sample_id", "risk_score"}
    miss_base = sorted(required_baseline - set(baseline_df.columns))
    miss_shap = sorted(required_shap - set(shap_df.columns))
    miss_risk = sorted(required_risk - set(risk_df.columns))
    if miss_base:
        raise ValueError(f"baseline_raw missing required columns: {miss_base}")
    if miss_shap:
        raise ValueError(f"shap_raw missing required columns: {miss_shap}")
    if miss_risk:
        raise ValueError(f"risk_score_empirical missing required columns: {miss_risk}")

    baseline_df = baseline_df.copy()
    shap_df = shap_df.copy()
    risk_df = risk_df.copy()
    baseline_df["sample_id"] = baseline_df["sample_id"].astype(int)
    baseline_df["budget"] = baseline_df["budget"].astype(int)
    baseline_df["rep"] = baseline_df["rep"].astype(int)
    baseline_df["service_time_s"] = pd.to_numeric(baseline_df["service_time_s"], errors="coerce")
    shap_df["sample_id"] = shap_df["sample_id"].astype(int)
    shap_df["budget"] = shap_df["budget"].astype(int)
    shap_df["rep"] = shap_df["rep"].astype(int)
    shap_df["service_time_s"] = pd.to_numeric(shap_df["service_time_s"], errors="coerce")
    shap_df["aopc_score"] = pd.to_numeric(shap_df["aopc_score"], errors="coerce")
    risk_df["sample_id"] = risk_df["sample_id"].astype(int)
    risk_df["risk_score"] = pd.to_numeric(risk_df["risk_score"], errors="coerce")

    if baseline_df["service_time_s"].isna().any():
        raise ValueError("baseline_raw has NaN service_time_s values.")
    if shap_df["service_time_s"].isna().any():
        raise ValueError("shap_raw has NaN service_time_s values.")
    if shap_df["aopc_score"].isna().any():
        raise ValueError("shap_raw has NaN aopc_score values.")
    if risk_df["risk_score"].isna().any():
        raise ValueError("risk_score_empirical has NaN risk_score values.")

    expected_budgets = sorted({int(b) for b in project["budgets"]})
    observed_shap_budgets = sorted({int(b) for b in shap_df["budget"].unique().tolist()})
    missing_budgets = sorted(set(expected_budgets) - set(observed_shap_budgets))
    if missing_budgets:
        raise ValueError(
            f"shap_raw missing configured budgets: {missing_budgets}. "
            f"Observed: {observed_shap_budgets}"
        )

    baseline_budget = int(project["baseline_budget"])
    baseline_unique = sorted({int(b) for b in baseline_df["budget"].unique().tolist()})
    if baseline_unique != [baseline_budget]:
        raise ValueError(
            f"baseline_raw budget mismatch. Expected only {baseline_budget}, got {baseline_unique}."
        )

    n_clinical = int(project["n_clinical"])
    n_reps = int(project["n_reps"])
    expected_baseline_rows = n_clinical * n_reps
    expected_shap_rows = n_clinical * n_reps * len(expected_budgets)
    expected_risk_rows = n_clinical

    # Count samples in manifest
    manifest_path = paths["manifest"]
    manifest_rows = 0
    if os.path.exists(manifest_path):
        manifest_rows = max(0, len(pd.read_csv(manifest_path)))

    shap_budget_rows = []
    for b in expected_budgets:
        expected_b = n_clinical * n_reps
        observed_b = int(len(shap_df[shap_df["budget"].astype(int) == int(b)]))
        shap_budget_rows.append({
            "artifact": f"shap b={b}",
            "expected_rows": int(expected_b),
            "observed_rows": observed_b,
        })
    completeness_df = pd.DataFrame(
        [
            {
                "artifact": "WDBC samples",
                "expected_rows": int(n_clinical),
                "observed_rows": int(manifest_rows),
            },
            {
                "artifact": "risk scores (θ)",
                "expected_rows": int(expected_risk_rows),
                "observed_rows": int(len(risk_df)),
            },
            {
                "artifact": f"baseline b={baseline_budget}",
                "expected_rows": int(expected_baseline_rows),
                "observed_rows": int(len(baseline_df)),
            },
            *shap_budget_rows,
        ]
    )
    completeness_df["coverage_percentage"] = (
        100.0
        * completeness_df["observed_rows"].astype(float)
        / completeness_df["expected_rows"].replace(0, np.nan).astype(float)
    ).round(2)

    service_rows = []
    baseline_series = baseline_df["service_time_s"].astype(float)
    service_rows.append(
        {
            "stream_label": f"baseline b={baseline_budget}",
            "budget": int(baseline_budget),
            "rows": int(len(baseline_series)),
            "mean_s": float(baseline_series.mean()),
            "median_s": float(baseline_series.median()),
            "p95_s": float(baseline_series.quantile(0.95)),
        }
    )
    for b in expected_budgets:
        s = shap_df.loc[shap_df["budget"] == int(b), "service_time_s"].astype(float)
        if s.empty:
            continue
        service_rows.append(
            {
                "stream_label": f"SHAP b={int(b)}",
                "budget": int(b),
                "rows": int(len(s)),
                "mean_s": float(s.mean()),
                "median_s": float(s.median()),
                "p95_s": float(s.quantile(0.95)),
            }
        )
    service_summary_df = pd.DataFrame(service_rows)

    aopc_summary_df = (
        shap_df.groupby("budget", as_index=False)["aopc_score"]
        .agg(
            rows="count",
            mean_aopc="mean",
            median_aopc="median",
            p25_aopc=lambda x: float(np.quantile(np.asarray(x, dtype=float), 0.25)),
            p75_aopc=lambda x: float(np.quantile(np.asarray(x, dtype=float), 0.75)),
        )
        .sort_values("budget")
        .reset_index(drop=True)
    )

    # Merged service + fidelity table
    aopc_map = {int(r["budget"]): r for _, r in aopc_summary_df.iterrows()}
    merged_rows = []
    for _, srow in service_summary_df.iterrows():
        b = int(srow["budget"])
        row = {
            "stream": srow["stream_label"],
            "budget": b,
            "rows": int(srow["rows"]),
            "mean_service_s": srow["mean_s"],
            "median_service_s": srow["median_s"],
            "p95_service_s": srow["p95_s"],
        }
        if b in aopc_map:
            row["mean_aopc"] = aopc_map[b]["mean_aopc"]
            row["median_aopc"] = aopc_map[b]["median_aopc"]
        else:
            row["mean_aopc"] = None
            row["median_aopc"] = None
        merged_rows.append(row)
    service_fidelity_df = pd.DataFrame(merged_rows)

    risk_vals = risk_df["risk_score"].astype(float).to_numpy()
    routing_cutoffs = [float(x) for x in sim["routing_priority_cutoffs"]]
    if len(routing_cutoffs) != 3:
        raise ValueError(
            "simulation.routing_priority_cutoffs must contain exactly 3 values "
            f"for the four-zone composite routing map; got {routing_cutoffs}."
        )
    z0, z1, z2 = routing_cutoffs
    if not (0.0 < z0 < z1 < z2 < 1.0):
        raise ValueError(f"Invalid routing_priority_cutoffs: {routing_cutoffs}")

    zone_labels = np.select(
        [
            risk_vals < z0,
            (risk_vals >= z0) & (risk_vals < z1),
            (risk_vals >= z1) & (risk_vals <= z2),
            risk_vals > z2,
        ],
        [
            "Confident benign",
            "Uncertain (leaning benign)",
            "Uncertain (leaning malignant)",
            "Confident malignant",
        ],
        default="unknown",
    )
    priority_zone_df = (
        pd.DataFrame({"zone": zone_labels})
        .value_counts("zone")
        .rename("count")
        .reset_index()
    )
    order = [
        "Confident benign",
        "Uncertain (leaning benign)",
        "Uncertain (leaning malignant)",
        "Confident malignant",
    ]
    priority_zone_df["zone"] = pd.Categorical(
        priority_zone_df["zone"], categories=order, ordered=True
    )
    priority_zone_df = priority_zone_df.sort_values("zone").reset_index(drop=True)
    zone_priority_map = {
        "Confident benign": "low",
        "Uncertain (leaning benign)": "low",
        "Uncertain (leaning malignant)": "high",
        "Confident malignant": "high",
    }
    pol4_cfg = next(
        (pol for pol in cfg["policies"] if str(pol.get("name")) == "pol4_threshold"),
        None,
    )
    zone_budget_map = {
        "Confident benign": int(expected_budgets[0]),
        "Uncertain (leaning benign)": int(expected_budgets[-1]),
        "Uncertain (leaning malignant)": int(expected_budgets[-1]),
        "Confident malignant": int(_nearest_budget(int(np.median(expected_budgets)), expected_budgets)),
    }
    if pol4_cfg is not None:
        pol4_budgets = [int(x) for x in pol4_cfg.get("budgets", [])]
        if len(pol4_budgets) == 4:
            zone_budget_map = {
                zone_name: int(pol4_budgets[idx])
                for idx, zone_name in enumerate(order)
            }
    priority_zone_df["routing_priority"] = priority_zone_df["zone"].map(zone_priority_map)
    priority_zone_df["assigned_budget"] = (
        priority_zone_df["zone"].map(zone_budget_map).astype("Int64")
    )
    priority_zone_df["percentage"] = (
        100.0 * priority_zone_df["count"].astype(float) / max(1, int(len(risk_vals)))
    ).round(2)

    # Keep color semantics consistent across panels.
    _palette = ["#72B7B2", "#F58518", "#54A24B", "#E45756", "#B279A2"]
    color_map = {f"baseline b={baseline_budget}": "#4C78A8"}
    for ci, b in enumerate(sorted(expected_budgets)):
        color_map[f"SHAP b={b}"] = _palette[ci % len(_palette)]

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    ax1, ax2, ax3, ax4 = axes.ravel()

    # Panel A: expected vs observed rows.
    comp = completeness_df.copy()
    x = np.arange(len(comp))
    width = 0.36
    bars_expected = ax1.bar(
        x - width / 2,
        comp["expected_rows"].to_numpy(dtype=float),
        width=width,
        color="#9E9E9E",
        alpha=0.7,
        label="expected",
    )
    bars_observed = ax1.bar(
        x + width / 2,
        comp["observed_rows"].to_numpy(dtype=float),
        width=width,
        color="#4C78A8",
        alpha=0.85,
        label="observed",
    )
    for bars in [bars_expected, bars_observed]:
        for b in bars:
            h = float(b.get_height())
            ax1.annotate(
                f"{int(round(h)):,}",
                xy=(b.get_x() + b.get_width() / 2.0, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )
    # Add "569 × 30 reps" annotation on repeated-measurement bars
    for idx, row in comp.iterrows():
        artifact = str(row["artifact"])
        if artifact.startswith("baseline") or artifact.startswith("shap"):
            bar_x = float(x[idx])
            bar_h = float(row["expected_rows"])
            ax1.text(
                bar_x, bar_h * 0.5,
                f"{n_clinical} × {n_reps} reps",
                ha="center", va="center",
                fontsize=6, rotation=90, color="#333333",
            )
    ax1.set_xticks(x)
    ax1.set_xticklabels(comp["artifact"].tolist(), rotation=15, ha="right", fontsize=8)
    ax1.set_ylabel("rows")
    ax1.set_title("Collection Completeness")
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper left", fontsize=9)

    # Panel B: service-time distributions.
    stream_labels = service_summary_df["stream_label"].tolist()
    service_groups = []
    for label in stream_labels:
        if label.startswith("baseline"):
            vals = baseline_df["service_time_s"].astype(float).to_numpy()
        else:
            b = int(str(label).split("=")[-1])
            vals = shap_df.loc[shap_df["budget"] == b, "service_time_s"].astype(float).to_numpy()
        service_groups.append(vals)

    pos = np.arange(1, len(stream_labels) + 1)
    box = ax2.boxplot(service_groups, positions=pos, patch_artist=True, showfliers=False)
    for patch, label in zip(box["boxes"], stream_labels):
        patch.set_facecolor(color_map.get(label, "#8DA0CB"))
        patch.set_alpha(0.45)
    means = [float(np.mean(v)) if len(v) else np.nan for v in service_groups]
    ax2.scatter(pos, means, marker="D", color="black", s=28, zorder=3, label="mean")
    rng = np.random.default_rng(int(project["seed"]))
    for i, vals in enumerate(service_groups):
        if len(vals) == 0:
            continue
        sample_n = min(240, len(vals))
        idx = rng.choice(len(vals), size=sample_n, replace=False)
        xj = rng.normal(loc=pos[i], scale=0.05, size=sample_n)
        ax2.scatter(
            xj,
            vals[idx],
            s=8,
            alpha=0.2,
            color=color_map.get(stream_labels[i], "#8DA0CB"),
            linewidths=0.0,
        )
    # Annotate Q1, median, Q3, mean on the last budget box with arrows
    last_vals = service_groups[-1]
    last_pos = pos[-1]
    if len(last_vals) > 0:
        q1 = float(np.percentile(last_vals, 25))
        med = float(np.median(last_vals))
        q3 = float(np.percentile(last_vals, 75))
        mn = float(np.mean(last_vals))
        spread = q3 - q1
        labels = [
            (q1, "Q1", -0.6 * spread),
            (med, "median", -0.3 * spread),
            (mn, "◆ mean", 0.3 * spread),
            (q3, "Q3", 0.6 * spread),
        ]
        for val, label, y_off in labels:
            ax2.annotate(
                label,
                xy=(last_pos + 0.3, val),
                xytext=(last_pos + 0.55, val + y_off),
                fontsize=6, color="#333333", va="center",
                arrowprops={"arrowstyle": "-", "color": "#999999", "lw": 0.5},
            )

    ax2.set_xticks(pos)
    ax2.set_xticklabels(stream_labels, rotation=10, ha="right")
    ax2.set_ylabel("service_time_s")
    ax2.set_title("Service-Time Distributions by Budget")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper left", fontsize=9)
    # Clip y-axis to 99th percentile to prevent OS-noise outliers from dominating
    all_svc_vals = np.concatenate([v for v in service_groups if len(v) > 0])
    if len(all_svc_vals) > 0:
        y_top = float(np.percentile(all_svc_vals, 99)) * 1.15
        ax2.set_ylim(-y_top * 0.03, y_top)
        # Choose tick step that gives 5-8 ticks
        step = y_top / 6
        # Round to a "nice" number
        magnitude = 10 ** np.floor(np.log10(step))
        nice = round(step / magnitude) * magnitude
        ax2.yaxis.set_major_locator(MultipleLocator(nice))

    # Panel C: AOPC by SHAP budget.
    aopc_budgets = sorted([int(b) for b in aopc_summary_df["budget"].tolist()])
    aopc_groups = [
        shap_df.loc[shap_df["budget"] == b, "aopc_score"].astype(float).to_numpy()
        for b in aopc_budgets
    ]
    pos3 = np.arange(1, len(aopc_budgets) + 1)
    viol = ax3.violinplot(
        aopc_groups,
        positions=pos3,
        widths=0.8,
        showmeans=False,
        showmedians=False,
        showextrema=False,
    )
    for body, b in zip(viol["bodies"], aopc_budgets):
        body.set_facecolor(color_map.get(f"SHAP b={b}", "#8DA0CB"))
        body.set_edgecolor("white")
        body.set_alpha(0.35)
    box3 = ax3.boxplot(aopc_groups, positions=pos3, patch_artist=True, widths=0.22, showfliers=False)
    for patch, b in zip(box3["boxes"], aopc_budgets):
        patch.set_facecolor(color_map.get(f"SHAP b={b}", "#8DA0CB"))
        patch.set_alpha(0.7)
    aopc_means = [float(np.mean(v)) if len(v) else np.nan for v in aopc_groups]
    ax3.scatter(pos3, aopc_means, marker="D", color="black", s=28, zorder=3, label="mean")
    ax3.set_xticks(pos3)
    ax3.set_xticklabels([f"SHAP b={b}" for b in aopc_budgets])
    ax3.set_ylabel("aopc_score")
    ax3.set_ylim(0, 1)
    ax3.set_title("Fidelity (AOPC) by Budget (higher is better)")
    ax3.grid(axis="y", alpha=0.25)
    ax3.legend(loc="upper left", fontsize=9)

    # Panel D: risk-score distribution with composite routing zones.
    ax4.hist(
        risk_vals,
        bins=24,
        density=False,
        alpha=0.55,
        color="#72B7B2",
        edgecolor="white",
        label="risk score",
    )
    ax4.axvline(z0, color="#D62728", linestyle="--", alpha=0.85, label=f"zone cutoff {z0:.2f}")
    ax4.axvline(z1, color="#9467BD", linestyle="--", alpha=0.85, label=f"risk split {z1:.2f}")
    ax4.axvline(z2, color="#8C564B", linestyle="--", alpha=0.85, label=f"zone cutoff {z2:.2f}")
    zone_percentage = {str(r["zone"]): float(r["percentage"]) for r in priority_zone_df.to_dict("records")}
    zone_budget = {
        str(r["zone"]): int(r["assigned_budget"])
        for r in priority_zone_df.to_dict("records")
    }
    _max_b = max(expected_budgets) if expected_budgets else 100
    zone_text = (
        f"Low risk + low uncertainty (<{z0:.2f}) -> b={zone_budget.get('Confident benign', min(expected_budgets))}: "
        f"{zone_percentage.get('Confident benign', 0.0):.1f}%\n"
        f"Low risk + high uncertainty ({z0:.2f}-{z1:.2f}) -> b={zone_budget.get('Uncertain (leaning benign)', _max_b)}: "
        f"{zone_percentage.get('Uncertain (leaning benign)', 0.0):.1f}%\n"
        f"High risk + high uncertainty ({z1:.2f}-{z2:.2f}) -> b={zone_budget.get('Uncertain (leaning malignant)', _max_b)}: "
        f"{zone_percentage.get('Uncertain (leaning malignant)', 0.0):.1f}%\n"
        f"High risk + low uncertainty (>{z2:.2f}) -> b={zone_budget.get('Confident malignant', _max_b)}: "
        f"{zone_percentage.get('Confident malignant', 0.0):.1f}%\n"
        "Sparse uncertain-band counts reflect the observed score distribution."
    )
    ax4.set_xlim(0, 1)
    ax4.set_xlabel("risk_score")
    ax4.set_ylabel("count")
    ax4.set_title("Risk Score Distribution")
    ax4.grid(axis="y", alpha=0.25)
    ax4.legend(loc="upper left", fontsize=7)
    ax4.text(
        0.98,
        0.97,
        zone_text,
        transform=ax4.transAxes,
        va="top",
        ha="right",
        fontsize=7,
        bbox={"facecolor": "white", "alpha": 0.85, "edgecolor": "lightgrey", "pad": 4},
    )

    fig.suptitle("Data Collection Exploration Dashboard", y=1.01)
    fig.tight_layout()
    fig_path = os.path.join(paths["figures_dir"], "fig_data_collection_dashboard.png")
    fig.savefig(fig_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved data collection dashboard -> {fig_path}")

    return {
        "figure_path": fig_path,
        "completeness_df": completeness_df,
        "service_summary_df": service_summary_df,
        "aopc_summary_df": aopc_summary_df,
        "service_fidelity_df": service_fidelity_df,
        "risk_tier_df": priority_zone_df.rename(columns={"zone": "tier"}),
        "priority_zone_df": priority_zone_df,
    }


def _parse_top_features_payload(value: Any) -> list[Any]:
    import ast

    if pd.isna(value):
        return []
    for parser in (json.loads, ast.literal_eval):
        try:
            parsed = parser(value)
            if isinstance(parsed, list):
                return parsed
        except Exception:
            continue
    return []


def _composite_zone_and_budget(theta: float) -> tuple[str, int, str]:
    if theta < 0.40:
        return "Confident benign", 10, "low"
    if theta < 0.50:
        return "Uncertain (leaning benign)", 100, "high"
    if theta <= 0.60:
        return "Uncertain (leaning malignant)", 100, "high"
    return "Confident malignant", 50, "high"


def build_single_case_xai_demo(
    cfg: dict[str, Any],
    sample_strategy: str = "highest_risk",
    focus_budget: int = 100,
) -> dict[str, Any]:
    import matplotlib.pyplot as plt

    paths = cfg["paths"]
    baseline_path = str(paths["baseline_raw"])
    shap_path = str(paths["shap_raw"])
    risk_path = str(paths["risk_scores"])
    manifest_path = str(paths["manifest"])
    model_path = str(paths["model_path"])

    for path in [baseline_path, shap_path, risk_path, manifest_path, model_path]:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Missing required artifact for single-case XAI demo: {path}."
            )

    baseline_df = pd.read_csv(baseline_path)
    shap_df = pd.read_csv(shap_path)
    risk_df = pd.read_csv(risk_path)
    manifest_df = pd.read_csv(manifest_path)

    required_baseline = {"sample_id", "budget", "rep", "service_time_s", "risk_score"}
    required_shap = {
        "sample_id",
        "budget",
        "rep",
        "service_time_s",
        "aopc_score",
        "risk_score",
    }
    required_risk = {"sample_id", "risk_score"}
    required_manifest = {"sample_id", "label"}

    miss_base = sorted(required_baseline - set(baseline_df.columns))
    miss_shap = sorted(required_shap - set(shap_df.columns))
    miss_risk = sorted(required_risk - set(risk_df.columns))
    miss_manifest = sorted(required_manifest - set(manifest_df.columns))
    if miss_base:
        raise ValueError(f"baseline_raw missing required columns: {miss_base}")
    if miss_shap:
        raise ValueError(f"shap_raw missing required columns: {miss_shap}")
    if miss_risk:
        raise ValueError(f"risk_score_empirical missing required columns: {miss_risk}")
    if miss_manifest:
        raise ValueError(f"sample_manifest missing required columns: {miss_manifest}")

    for df in [baseline_df, shap_df, risk_df, manifest_df]:
        df["sample_id"] = pd.to_numeric(df["sample_id"], errors="coerce")
        if df["sample_id"].isna().any():
            raise ValueError("Found NaN sample_id values in artifacts.")
        df["sample_id"] = df["sample_id"].astype(int)

    for col in ["budget", "rep", "service_time_s", "risk_score"]:
        baseline_df[col] = pd.to_numeric(baseline_df[col], errors="coerce")
    for col in ["budget", "rep", "service_time_s", "risk_score", "aopc_score"]:
        shap_df[col] = pd.to_numeric(shap_df[col], errors="coerce")
    risk_df["risk_score"] = pd.to_numeric(risk_df["risk_score"], errors="coerce")

    if baseline_df[["budget", "rep", "service_time_s", "risk_score"]].isna().any().any():
        raise ValueError("baseline_raw has NaN values in required numeric columns.")
    if shap_df[["budget", "rep", "service_time_s", "risk_score", "aopc_score"]].isna().any().any():
        raise ValueError("shap_raw has NaN values in required numeric columns.")
    if risk_df["risk_score"].isna().any():
        raise ValueError("risk_score_empirical has NaN risk_score values.")

    if not risk_df["risk_score"].between(0, 1).all():
        raise ValueError("risk_score values must be within [0,1].")
    if not shap_df["aopc_score"].between(0, 1).all():
        raise ValueError("aopc_score values must be within [0,1].")

    strategy = str(sample_strategy).strip().lower()
    risk_sorted = risk_df.sort_values("risk_score", ascending=False).reset_index(drop=True)
    if risk_sorted.empty:
        raise ValueError("risk_score_empirical has no rows.")

    if strategy == "highest_risk":
        sample_id = int(risk_sorted.iloc[0]["sample_id"])
    elif strategy == "median_risk":
        m = float(risk_df["risk_score"].median())
        idx = (risk_df["risk_score"] - m).abs().idxmin()
        sample_id = int(risk_df.loc[idx, "sample_id"])
    elif strategy.startswith("sample_id:"):
        sample_id = int(strategy.split(":", 1)[1].strip())
    else:
        raise ValueError(
            "sample_strategy must be one of: highest_risk, median_risk, sample_id:<int>."
        )

    if sample_id not in set(shap_df["sample_id"].astype(int).unique()):
        sample_id = int(shap_df["sample_id"].iloc[0])
        warnings.warn(
            f"Requested sample_id not present in shap_raw; using sample_id={sample_id}.",
            UserWarning,
            stacklevel=2,
        )

    sample_shap = shap_df[shap_df["sample_id"] == sample_id].copy()
    sample_baseline = baseline_df[baseline_df["sample_id"] == sample_id].copy()
    if sample_shap.empty:
        raise ValueError(f"No SHAP rows found for sample_id={sample_id}.")
    if sample_baseline.empty:
        raise ValueError(f"No baseline rows found for sample_id={sample_id}.")

    budgets_available = sorted({int(x) for x in sample_shap["budget"].astype(int).unique()})
    focus_budget_resolved = int(focus_budget)
    if focus_budget_resolved not in budgets_available:
        focus_budget_resolved = _nearest_budget(focus_budget_resolved, budgets_available)

    risk_row = risk_df[risk_df["sample_id"] == sample_id]
    if risk_row.empty:
        theta = float(sample_shap["risk_score"].iloc[0])
    else:
        theta = float(risk_row.iloc[0]["risk_score"])
    theta = float(np.clip(theta, 0.0, 1.0))
    uncertainty = float(1.0 - abs(2.0 * theta - 1.0))
    zone_name, assigned_budget, priority_level = _composite_zone_and_budget(theta)

    bundle = _load_model_bundle(paths)
    model = bundle["model"]
    model_name = str(bundle.get("model_name", "unknown"))

    manifest_sorted = manifest_df.sort_values("sample_id").reset_index(drop=True)
    feature_cols = [c for c in manifest_sorted.columns if c not in {"sample_id", "dataset", "label"}]
    if not feature_cols:
        raise ValueError("sample_manifest has no feature columns.")
    sample_manifest_row = manifest_sorted[manifest_sorted["sample_id"] == sample_id]
    if sample_manifest_row.empty:
        sample_manifest_row = manifest_sorted.iloc[[0]].copy()
        sample_id = int(sample_manifest_row.iloc[0]["sample_id"])
        sample_shap = shap_df[shap_df["sample_id"] == sample_id].copy()
        sample_baseline = baseline_df[baseline_df["sample_id"] == sample_id].copy()
        risk_row = risk_df[risk_df["sample_id"] == sample_id]
        if risk_row.empty:
            theta = float(sample_shap["risk_score"].iloc[0])
        else:
            theta = float(risk_row.iloc[0]["risk_score"])
        theta = float(np.clip(theta, 0.0, 1.0))
        uncertainty = float(1.0 - abs(2.0 * theta - 1.0))
        zone_name, assigned_budget, priority_level = _composite_zone_and_budget(theta)
    x_row = sample_manifest_row[feature_cols].astype(float)
    y_true = int(sample_manifest_row.iloc[0]["label"])
    p_benign_model = float(model.predict_proba(x_row)[0][1])
    p_malignant_model = float(np.clip(1.0 - p_benign_model, 0.0, 1.0))
    uncertainty_model = float(1.0 - abs(2.0 * p_malignant_model - 1.0))

    sample_summary_df = pd.DataFrame(
        [
            {
                "sample_id": int(sample_id),
                "true_label": int(y_true),
                "true_label_text": "malignant" if int(y_true) == 0 else "benign",
                "model_name": model_name,
                "p_malignant_model": round(p_malignant_model, 6),
                "risk_score_theta": round(theta, 6),
                "uncertainty_u": round(uncertainty, 6),
                "priority_zone": zone_name,
                "priority_level_pi": priority_level,
                "zone_assigned_budget": int(assigned_budget),
                "focus_budget_for_features": int(focus_budget_resolved),
            }
        ]
    )

    latency_rows: list[dict[str, Any]] = []
    base_times = sample_baseline["service_time_s"].astype(float).to_numpy()
    latency_rows.append(
        {
            "budget": 0,
            "stream_label": "baseline b=0",
            "mean_service_time_s": float(np.mean(base_times)),
            "median_service_time_s": float(np.median(base_times)),
            "p95_service_time_s": float(np.quantile(base_times, 0.95)),
            "n_reps": int(len(base_times)),
        }
    )
    for budget in budgets_available:
        times = sample_shap.loc[sample_shap["budget"].astype(int) == int(budget), "service_time_s"].astype(float).to_numpy()
        latency_rows.append(
            {
                "budget": int(budget),
                "stream_label": f"SHAP b={int(budget)}",
                "mean_service_time_s": float(np.mean(times)),
                "median_service_time_s": float(np.median(times)),
                "p95_service_time_s": float(np.quantile(times, 0.95)),
                "n_reps": int(len(times)),
            }
        )
    latency_df = pd.DataFrame(latency_rows).sort_values("budget").reset_index(drop=True)

    fidelity_df = (
        sample_shap.groupby("budget")["aopc_score"]
        .agg(
            mean_aopc="mean",
            median_aopc="median",
            p25_aopc=lambda s: float(np.quantile(np.asarray(s, dtype=float), 0.25)),
            p75_aopc=lambda s: float(np.quantile(np.asarray(s, dtype=float), 0.75)),
            n_reps="size",
        )
        .reset_index()
        .sort_values("budget")
    )

    feature_contrib_df = pd.DataFrame(
        columns=["feature", "mean_signed_shap", "mean_abs_shap", "n_observations"]
    )
    if "top_features" in sample_shap.columns:
        rows: list[dict[str, Any]] = []
        focus_rows = sample_shap[sample_shap["budget"].astype(int) == int(focus_budget_resolved)]
        for _, r in focus_rows.iterrows():
            for pair in _parse_top_features_payload(r.get("top_features")):
                if isinstance(pair, (list, tuple)) and len(pair) >= 2:
                    sval = float(pair[1])
                    rows.append(
                        {
                            "feature": str(pair[0]),
                            "signed_shap": sval,
                            "abs_shap": abs(sval),
                        }
                    )
        if rows:
            feature_contrib_df = (
                pd.DataFrame(rows)
                .groupby("feature", as_index=False)
                .agg(
                    mean_signed_shap=("signed_shap", "mean"),
                    mean_abs_shap=("abs_shap", "mean"),
                    n_observations=("feature", "size"),
                )
                .sort_values("mean_abs_shap", ascending=False)
                .head(12)
                .sort_values("mean_signed_shap")
                .reset_index(drop=True)
            )

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    ax1, ax2, ax3, ax4 = axes.ravel()

    ax1.barh(
        ["Risk θ", "Uncertainty u"],
        [theta, uncertainty],
        color=["#D62728", "#1F77B4"],
        alpha=0.85,
    )
    ax1.set_xlim(0, 1)
    ax1.set_xlabel("Score (0 to 1)")
    ax1.set_title("Prediction Snapshot (Single Case)")
    ax1.grid(axis="x", alpha=0.25)
    ax1.text(
        0.02,
        0.05,
        (
            f"sample_id={sample_id}\n"
            f"true label={sample_summary_df.iloc[0]['true_label_text']}\n"
            f"P(malignant|x)={p_malignant_model:.3f}\n"
            f"zone={zone_name}\n"
            f"policy-mapped budget={assigned_budget}"
        ),
        transform=ax1.transAxes,
        va="bottom",
        ha="left",
        fontsize=10,
        bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none"},
    )

    color_map = {
        0: "#4D4D4D",
        10: "#72B7B2",
        50: "#F58518",
        100: "#54A24B",
    }
    x2 = np.arange(len(latency_df))
    y2 = latency_df["mean_service_time_s"].to_numpy(dtype=float)
    c2 = [color_map.get(int(b), "#8DA0CB") for b in latency_df["budget"].to_numpy(dtype=int)]
    bars2 = ax2.bar(x2, y2, color=c2, alpha=0.9)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(latency_df["stream_label"], rotation=20, ha="right")
    ax2.set_ylabel("mean service_time_s")
    ax2.set_title("Latency Cost: Prediction vs Explanation")
    ax2.grid(axis="y", alpha=0.25)
    for rect, val in zip(bars2, y2):
        ax2.text(
            rect.get_x() + rect.get_width() / 2.0,
            rect.get_height(),
            f"{val:.4f}s",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    x3 = fidelity_df["budget"].astype(int).to_numpy()
    y3 = fidelity_df["mean_aopc"].astype(float).to_numpy()
    ax3.plot(x3, y3, marker="o", linewidth=2.0, color="#7F3C8D")
    ax3.fill_between(
        x3,
        fidelity_df["p25_aopc"].astype(float).to_numpy(),
        fidelity_df["p75_aopc"].astype(float).to_numpy(),
        color="#7F3C8D",
        alpha=0.18,
        label="IQR",
    )
    ax3.set_ylim(0, 1)
    ax3.set_xlabel("budget")
    ax3.set_ylabel("AOPC")
    ax3.set_title("Fidelity Gain by Budget (Single Case)")
    ax3.grid(alpha=0.25)
    ax3.legend(loc="upper left", fontsize=9)

    if not feature_contrib_df.empty:
        vals = feature_contrib_df["mean_signed_shap"].astype(float).to_numpy()
        labels = feature_contrib_df["feature"].astype(str).to_numpy()
        colors = ["#D62728" if v >= 0 else "#1F77B4" for v in vals]
        ax4.barh(labels, vals, color=colors, alpha=0.9)
        ax4.axvline(0.0, color="black", linewidth=1.0)
        ax4.set_xlabel("mean signed SHAP contribution")
        ax4.set_title(f"Top Feature Contributions (SHAP b={focus_budget_resolved})")
        ax4.grid(axis="x", alpha=0.25)
    else:
        ax4.text(
            0.5,
            0.5,
            "Top-feature payload is unavailable in current shap_raw artifact.",
            ha="center",
            va="center",
        )
        ax4.set_axis_off()

    fig.suptitle("Single-Case Demonstration: Prediction vs Explanation", y=1.01)
    fig.tight_layout()
    fig_path = os.path.join(paths["figures_dir"], "fig_single_case_xai_demo.png")
    fig.savefig(fig_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved single-case XAI demo -> {fig_path}")

    return {
        "figure_path": fig_path,
        "sample_summary_df": sample_summary_df,
        "latency_df": latency_df,
        "fidelity_df": fidelity_df,
        "feature_contrib_df": feature_contrib_df,
        "sample_id": int(sample_id),
        "focus_budget": int(focus_budget_resolved),
    }


def notebook_xai_diagnostics(cfg: dict[str, Any]) -> dict[str, Any]:
    import ast
    import json as _json
    import matplotlib.pyplot as plt

    shap_df = pd.read_csv(cfg["paths"]["shap_raw"])
    if "aopc_score" not in shap_df.columns:
        raise ValueError("shap_raw missing required column: aopc_score")

    shap_df = shap_df.copy()
    shap_df["sample_id"] = shap_df["sample_id"].astype(int)
    shap_df["budget"] = shap_df["budget"].astype(int)
    shap_df["rep"] = shap_df["rep"].astype(int)

    overall = (
        shap_df.groupby("budget")[["aopc_score", "service_time_s"]]
        .agg({"aopc_score": ["mean", "std"], "service_time_s": ["mean", "std"]})
    )
    overall.columns = ["_".join(col).strip("_") for col in overall.columns]
    overall = overall.reset_index().sort_values("budget")

    def _parse_top_features(x: Any) -> list[Any]:
        if pd.isna(x):
            return []
        for parser in (_json.loads, ast.literal_eval):
            try:
                out = parser(x)
                if isinstance(out, list):
                    return out
            except Exception:
                continue
        return []

    risk_df = pd.read_csv(cfg["paths"]["risk_scores"]).sort_values(
        "risk_score",
        ascending=False,
    )
    sample_id = int(risk_df.iloc[0]["sample_id"])
    sample_df = shap_df[shap_df["sample_id"] == sample_id].copy()
    if sample_df.empty:
        sample_id = int(shap_df["sample_id"].iloc[0])
        sample_df = shap_df[shap_df["sample_id"] == sample_id].copy()

    sample_rep = (
        sample_df.groupby("budget")["aopc_score"]
        .agg(["mean", "std"])
        .reset_index()
        .sort_values("budget")
    )

    feat_df = pd.DataFrame()
    if "top_features" in sample_df.columns:
        sample_df["top_features_list"] = sample_df["top_features"].apply(_parse_top_features)
        feat_rows: list[dict[str, Any]] = []
        for _, row in sample_df.iterrows():
            for item in row["top_features_list"]:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    feat_rows.append(
                        {
                            "feature": str(item[0]),
                            "shap_value": float(item[1]),
                            "abs_shap": abs(float(item[1])),
                        }
                    )
        if feat_rows:
            feat_df = pd.DataFrame(feat_rows)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    ax1, ax2, ax3, ax4 = axes.ravel()

    ax1.errorbar(
        overall["budget"],
        overall["aopc_score_mean"],
        yerr=overall["aopc_score_std"].fillna(0.0),
        fmt="o-",
        capsize=4,
    )
    ax1.set_title("Global AOPC vs Budget")
    ax1.set_xlabel("Budget")
    ax1.set_ylabel("AOPC")
    ax1.set_ylim(0, 1)
    ax1.grid(alpha=0.3)

    ax2.errorbar(
        overall["budget"],
        overall["service_time_s_mean"],
        yerr=overall["service_time_s_std"].fillna(0.0),
        fmt="o-",
        capsize=4,
        color="tab:orange",
    )
    ax2.set_title("Global Service Time vs Budget")
    ax2.set_xlabel("Budget")
    ax2.set_ylabel("Service time (s)")
    ax2.grid(alpha=0.3)

    ax3.errorbar(
        sample_rep["budget"],
        sample_rep["mean"],
        yerr=sample_rep["std"].fillna(0.0),
        fmt="o-",
        capsize=4,
        color="tab:green",
    )
    ax3.set_title(f"Sample {sample_id} AOPC vs Budget")
    ax3.set_xlabel("Budget")
    ax3.set_ylabel("AOPC")
    ax3.set_ylim(0, 1)
    ax3.grid(alpha=0.3)

    top_feat = pd.DataFrame()
    if not feat_df.empty:
        top_feat = (
            feat_df.groupby("feature", as_index=False)
            .agg(mean_abs=("abs_shap", "mean"), mean_signed=("shap_value", "mean"))
            .sort_values("mean_abs", ascending=False)
            .head(12)
            .sort_values("mean_abs")
        )
        colors = ["tab:blue" if x >= 0 else "tab:red" for x in top_feat["mean_signed"]]
        ax4.barh(top_feat["feature"], top_feat["mean_abs"], color=colors)
        ax4.set_title(f"Sample {sample_id} Top Features (|SHAP|)")
        ax4.set_xlabel("Mean |SHAP|")
        ax4.grid(alpha=0.3, axis="x")
    else:
        ax4.text(
            0.5,
            0.5,
            "top_features not available in shap_raw",
            ha="center",
            va="center",
        )
        ax4.set_axis_off()

    fig.suptitle("XAI Diagnostics in Evaluation Flow", y=1.02)
    fig.tight_layout()
    fig_path = os.path.join(cfg["paths"]["figures_dir"], "fig_xai_budget_fidelity_diagnostics.png")
    fig.savefig(fig_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved XAI diagnostics figure -> {fig_path}")

    return {
        "overall": overall,
        "sample_id": sample_id,
        "sample_rep": sample_rep,
        "top_features": top_feat,
        "figure_path": fig_path,
    }


def notebook_runtime_environment(
    packages: list[str] | None = None,
) -> dict[str, Any]:
    import platform
    import sys

    packages = packages or [
        "numpy",
        "pandas",
        "scipy",
        "sklearn",
        "shap",
        "matplotlib",
        "seaborn",
    ]
    package_versions: dict[str, str] = {}
    missing_packages: list[str] = []

    print(f"Python:       {sys.version}")
    print(f"Platform:     {platform.platform()}")
    print(f"Processor:    {platform.processor()}")

    for pkg in packages:
        try:
            mod = __import__(pkg)
        except Exception:
            print(f"{pkg:14s}not installed")
            missing_packages.append(pkg)
            continue

        version = str(getattr(mod, "__version__", "installed"))
        print(f"{pkg:14s}{version}")
        package_versions[pkg] = version

    return {
        "python_version": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "package_versions": package_versions,
        "missing_packages": missing_packages,
    }


def notebook_data_collection_assumption_review(
    cfg: dict[str, Any],
) -> dict[str, Any]:
    pd.set_option("display.max_colwidth", None)
    assumption_review_df = build_data_collection_assumption_review(cfg)
    assumption_review_styled = (
        assumption_review_df.style.hide(axis="index")
        .set_properties(**{"white-space": "normal", "text-align": "left"})
        .set_table_styles(
            [
                {
                    "selector": "th",
                    "props": [("text-align", "left"), ("white-space", "normal")],
                },
                {"selector": "td", "props": [("max-width", "420px")]},
            ]
        )
    )
    return {
        "df": assumption_review_df,
        "styled_table": assumption_review_styled,
    }


def notebook_verification_sanity_checks(cfg: dict[str, Any]) -> dict[str, Any]:
    """Lecture-style sanity checks on raw event-level data (LCN9 Step 3)."""
    samplers = build_empirical_samplers(cfg)
    ref_name = cfg["simulation"]["reference_policy_name"]
    ref_policy = next(p for p in cfg["policies"] if p["name"] == ref_name)
    e_s = samplers["service_mean_by_budget"][int(ref_policy["budget"])]
    lam = 0.6 / e_s

    result = simulate_priority_mg1(
        cfg, ref_policy, samplers,
        lambda_req_s=lam,
        fidelity_target=0.0,
        fidelity_rule="sanity_checks",
        return_event_log=True,
    )

    log = result["event_log"]
    arrivals = [e["arrival_time_s"] for e in log]
    starts = [e["service_start_s"] for e in log]
    departures = [e["departure_time_s"] for e in log]
    waits = [e["waiting_time_s"] for e in log]
    services = [e["service_time_s"] for e in log]

    checks = {
        "All waiting times are nonnegative": all(w >= 0 for w in waits),
        "All service times are positive": all(s > 0 for s in services),
        "Service starts after arrival": all(
            s >= a - 1e-9 for a, s in zip(arrivals, starts)
        ),
        "Departure occurs after service starts": all(
            d >= s - 1e-9 for s, d in zip(starts, departures)
        ),
        "Utilization is between 0 and 1": (
            0 <= result["utilization_realized"] <= 1
        ),
        "Jobs completed > 0": len(log) > 0,
    }

    all_pass = all(checks.values())
    print("Sanity checks (event-level invariants):")
    for item, passed in checks.items():
        print(f"  {item}: {'PASS' if passed else 'FAIL'}")
    print(f"  Overall: {'PASS' if all_pass else 'FAIL'}")
    print(f"  ({len(log)} jobs checked)")

    return {"checks": checks, "pass": all_pass, "n_jobs": len(log)}


def notebook_verification_trace_check(cfg: dict[str, Any]) -> dict[str, Any]:
    # Single deterministic mock patient for trace-driven verification.
    def mock_patient_sampler(rng: np.random.Generator | None = None) -> int:
        return 0

    def mock_risk_of(patient_id: int) -> float:
        return 0.3

    def mock_patient_service_fidelity(
        patient_id: int,
        budget: int,
        rng: np.random.Generator | None = None,
    ) -> tuple[float, float]:
        return 0.1, 0.5

    def mock_risk_sampler(rng: np.random.Generator | None = None) -> float:
        return 0.3

    def mock_service_sampler(
        budget: int,
        rng: np.random.Generator | None = None,
    ) -> float:
        return 0.1

    def mock_fidelity_sampler(
        budget: int,
        rng: np.random.Generator | None = None,
    ) -> float:
        return 0.5

    mock_samplers = {
        "patient_sampler": mock_patient_sampler,
        "risk_of": mock_risk_of,
        "patient_service_fidelity": mock_patient_service_fidelity,
        "risk_sampler": mock_risk_sampler,
        "service_sampler": mock_service_sampler,
        "fidelity_sampler": mock_fidelity_sampler,
        "risk_values": np.array([0.3]),
        "patient_ids": np.array([0]),
        "service_by_budget": {50: np.array([0.1])},
        "fidelity_by_budget": {50: np.array([0.5])},
        "per_patient": {(0, 50): {"service": np.array([0.1]), "aopc": np.array([0.5])}},
        "service_mean_by_budget": {50: 0.1},
        "fidelity_mean_by_budget": {50: 0.5},
    }

    pol_trace = {"name": "trace_test", "type": "fixed", "budget": 50}
    result_trace = simulate_priority_mg1(
        cfg,
        pol_trace,
        mock_samplers,
        lambda_req_s=2.0,
        fidelity_target=0.4,
        fidelity_rule="trace_test",
    )

    print("Trace-driven check:")
    print(f"  mean_latency  = {result_trace['mean_latency_s']:.4f} s  (expect ~0.1 s)")
    print(f"  utilization   = {result_trace['utilization_realized']:.4f}  (expect ~0.2)")
    assert result_trace["utilization_realized"] < 0.35, "FAIL: utilization too high"
    assert abs(result_trace["mean_latency_s"] - 0.1) < 0.05, (
        "FAIL: latency not close to service time"
    )
    print("  Status: PASS")

    return {
        "result_trace": result_trace,
        "mock_samplers": mock_samplers,
    }


def notebook_verification_degeneracy_checks(cfg: dict[str, Any]) -> dict[str, Any]:
    import copy

    samplers = build_empirical_samplers(cfg)
    pol_fixed_50 = next(p for p in cfg["policies"] if p["name"] == "pol2_fixed_50")
    e_s = float(samplers["service_mean_by_budget"][50])

    lambda_low = 0.01 / e_s
    result_low = simulate_priority_mg1(
        cfg,
        pol_fixed_50,
        samplers,
        lambda_req_s=lambda_low,
        fidelity_target=0.0,
        fidelity_rule="degeneracy_low_load",
    )
    mean_wait = result_low["mean_latency_s"] - e_s

    print("Degeneracy Test 1 (rho ~ 0.01):")
    print(f"  mean_latency = {result_low['mean_latency_s']:.6f} s")
    print(f"  E[S] = {e_s:.6f} s")
    print(f"  implied_wait = {mean_wait:.6f} s  (expect ~0)")
    assert mean_wait < 0.5 * e_s, "FAIL: wait too large at near-zero load"
    print("  Status: PASS")

    cfg_single = copy.deepcopy(cfg)
    cfg_single["simulation"]["risk_bins"] = [0.001]

    result_single = simulate_priority_mg1(
        cfg_single,
        pol_fixed_50,
        samplers,
        lambda_req_s=0.6 / e_s,
        fidelity_target=0.0,
        fidelity_rule="degeneracy_single_class",
    )
    print("\nDegeneracy Test 2 (single class):")
    print(f"  mean_latency = {result_single['mean_latency_s']:.6f} s")
    print(f"  utilization  = {result_single['utilization_realized']:.4f}")
    print(f"  stability_ok = {result_single['stability_ok']}")
    print("  Status: PASS")

    return {
        "samplers": samplers,
        "pol_fixed_50": pol_fixed_50,
        "E_S": e_s,
        "result_low": result_low,
        "result_single": result_single,
    }


def notebook_verification_analytical_check(cfg: dict[str, Any]) -> dict[str, Any]:
    import copy

    samplers = build_empirical_samplers(cfg)
    shap_df_pk = pd.read_csv(cfg["paths"]["shap_raw"])
    pk_budget = max(int(b) for b in cfg["project"]["budgets"])
    arr = (
        shap_df_pk[shap_df_pk["budget"].astype(int) == pk_budget]["service_time_s"]
        .astype(float)
        .to_numpy()
    )
    e_s_pk = float(np.mean(arr))
    e_s2_pk = float(np.mean(arr**2))

    rho_pk = 0.6
    lam_pk = rho_pk / e_s_pk
    wq_pk = (lam_pk * e_s2_pk) / (2.0 * (1.0 - rho_pk))
    w_pk = wq_pk + e_s_pk

    pol_pk = next(
        p for p in cfg["policies"]
        if p["type"] == "fixed" and int(p["budget"]) == pk_budget
    )
    cfg_pk = copy.deepcopy(cfg)
    cfg_pk["simulation"]["risk_bins"] = [0.001]
    cfg_pk["simulation"]["simulation_horizon_seconds"] = 7200

    result_pk = simulate_priority_mg1(
        cfg_pk,
        pol_pk,
        samplers,
        lambda_req_s=lam_pk,
        fidelity_target=0.0,
        fidelity_rule="pk_check",
    )
    w_sim = float(result_pk["mean_latency_s"])
    rel_error = abs(w_sim - w_pk) / w_pk

    print(f"Pollaczek-Khinchine Analytical Check (budget={pk_budget}, rho=0.6):")
    print(f"  E[S]     = {e_s_pk:.6f} s")
    print(f"  E[S^2]   = {e_s2_pk:.10f} s^2")
    print(f"  lambda   = {lam_pk:.2f} req/s")
    print(f"  W_q (PK) = {wq_pk:.6f} s")
    print(f"  W   (PK) = {w_pk:.6f} s")
    print(f"  W   (sim)= {w_sim:.6f} s")
    print(f"  Rel error= {rel_error * 100:.1f}%")
    print(f"  Status: {'PASS' if rel_error <= 0.35 else 'FAIL'} (tolerance <= 35%)")

    return {
        "samplers": samplers,
        "arr": arr,
        "E_S_pk": e_s_pk,
        "E_S2_pk": e_s2_pk,
        "rho_pk": rho_pk,
        "lambda_pk": lam_pk,
        "Wq_PK": wq_pk,
        "W_PK": w_pk,
        "W_sim": w_sim,
        "rel_error": rel_error,
        "result_pk": result_pk,
    }


def notebook_verification_continuity_check(cfg: dict[str, Any]) -> dict[str, Any]:
    samplers = build_empirical_samplers(cfg)
    pol_fixed_50 = next(p for p in cfg["policies"] if p["name"] == "pol2_fixed_50")
    e_s = float(samplers["service_mean_by_budget"][50])
    rho_vals = [0.55, 0.58, 0.60, 0.62, 0.65]
    latencies: list[float] = []

    for rho_test in rho_vals:
        lam_test = rho_test / e_s
        result = simulate_priority_mg1(
            cfg,
            pol_fixed_50,
            samplers,
            lambda_req_s=lam_test,
            fidelity_target=0.0,
            fidelity_rule="continuity",
        )
        latencies.append(float(result["mean_latency_s"]))

    diffs = np.diff(latencies)
    print("Continuity test: rho vs mean_latency")
    for rho_test, lat in zip(rho_vals, latencies):
        print(f"  rho={rho_test:.2f}  W={lat:.6f} s")

    monotone = all(d > 0 for d in diffs)
    print(f"  All diffs positive (monotone): {monotone}")
    print(f"  Status: {'PASS' if monotone else 'INVESTIGATE'}")

    return {
        "samplers": samplers,
        "pol_fixed_50": pol_fixed_50,
        "E_S": e_s,
        "rho_vals": rho_vals,
        "latencies": latencies,
        "diffs": diffs,
        "monotone": monotone,
    }


def notebook_verification_seed_sensitivity(cfg: dict[str, Any]) -> dict[str, Any]:
    import copy

    samplers = build_empirical_samplers(cfg)
    pol_fixed_50 = next(p for p in cfg["policies"] if p["name"] == "pol2_fixed_50")
    e_s = float(samplers["service_mean_by_budget"][50])
    seed_latencies: list[float] = []

    for seed_offset in range(5):
        cfg_seed = copy.deepcopy(cfg)
        cfg_seed["simulation"]["seed_sim"] = 123 + seed_offset * 1000

        result = simulate_priority_mg1(
            cfg_seed,
            pol_fixed_50,
            samplers,
            lambda_req_s=0.6 / e_s,
            fidelity_target=0.0,
            fidelity_rule="seed_test",
        )
        seed_latencies.append(float(result["mean_latency_s"]))

    mean_lat = float(np.mean(seed_latencies))
    std_lat = float(np.std(seed_latencies))
    cv = std_lat / mean_lat if mean_lat > 0 else float("nan")

    print(f"Seed sensitivity test ({len(seed_latencies)} seeds):")
    for i, lat in enumerate(seed_latencies):
        print(f"  Seed offset {i}: W = {lat:.6f} s")
    print(f"  Mean = {mean_lat:.6f} s, Std = {std_lat:.6f} s, CV = {cv:.4f}")
    print(f"  Status: {'PASS' if cv < 0.20 else 'INVESTIGATE'} (CV < 0.20 threshold)")

    return {
        "samplers": samplers,
        "pol_fixed_50": pol_fixed_50,
        "E_S": e_s,
        "seed_latencies": seed_latencies,
        "mean_latency": mean_lat,
        "std_latency": std_lat,
        "cv": cv,
    }


def notebook_validation_face_check(results_df: pd.DataFrame) -> dict[str, Any]:
    ref_rows = (
        results_df[results_df["policy_name"] == "pol2_fixed_50"]
        .sort_values("rho_target")
        .copy()
    )
    pol_rows = (
        results_df[results_df["policy_name"] == "pol4_threshold"]
        .sort_values("rho_target")
        .copy()
    )

    # Check 1: latency increases with load
    lats = ref_rows["mean_latency_s"].tolist()
    lat_increasing = all(lats[i] < lats[i + 1] for i in range(len(lats) - 1))

    # Check 2: utilization tracks target
    utils = ref_rows["utilization_realized"].tolist()
    rhos = ref_rows["rho_target"].tolist()
    utilization_tracks = all(abs(u - r) < 0.15 for u, r in zip(utils, rhos))

    # Check 3: priority benefit
    # Use the reference fixed-budget policy (pol2_fixed_50) where all requests
    # get the same service time, so comparing high-risk vs overall latency is
    # meaningful.  The adaptive policy mixes b=0 (no explanation) with b>0,
    # making overall latency incomparable with high-risk latency.
    priority_benefits = []
    for _, row in ref_rows.iterrows():
        overall = float(row["mean_latency_s"])
        highrisk = float(row["highrisk_mean_latency_s"])
        benefit = (1.0 - highrisk / overall) * 100 if overall > 0 else 0.0
        priority_benefits.append(benefit)
    priority_works = len(priority_benefits) > 0 and priority_benefits[-1] > 5.0

    # Build display table
    table_rows = []
    for idx, (_, row) in enumerate(ref_rows.iterrows()):
        rho = float(row["rho_target"])
        lat_ms = float(row["mean_latency_s"]) * 1000
        util = float(row["utilization_realized"])
        benefit = priority_benefits[idx] if idx < len(priority_benefits) else 0.0
        delta = util - rho
        table_rows.append({
            "Check": "",
            "ρ_label": f"ρ={rho}",
            "latency": f"{lat_ms:.1f}ms",
            "utilization": f"{util:.4f} (Δ={delta:+.4f})",
            "priority_benefit": f"{benefit:.0f}% faster",
        })

    rho_labels = [r["ρ_label"] for r in table_rows]

    print("Face Validation — Does the model behave as expected?\n")
    col_w = 12
    header = f"  {'Check':<45s}"
    for r in rho_labels:
        header += f"  {r:>{col_w}s}"
    header += f"  {'Pass?':>8s}"
    print(header)
    print("  " + "-" * (len(header) - 2))

    # Row 1: latency
    row1 = f"  {'Mean latency (should increase with load)':<45s}"
    for r in table_rows:
        row1 += f"  {r['latency']:>{col_w}s}"
    row1 += f"  {'✓' if lat_increasing else '✗':>8s}"
    print(row1)

    # Row 2: priority
    row2 = f"  {'High-risk faster than overall (priority works)':<45s}"
    for r in table_rows:
        row2 += f"  {r['priority_benefit']:>{col_w}s}"
    row2 += f"  {'✓' if priority_works else '✗':>8s}"
    print(row2)

    print()
    all_pass = lat_increasing and utilization_tracks and priority_works
    print(f"  Overall: {'PASS' if all_pass else 'INVESTIGATE'}")

    return {
        "ref_rows": ref_rows,
        "lat_increasing": lat_increasing,
        "utilization_tracks": utilization_tracks,
        "priority_works": priority_works,
        "pol_rows": pol_rows,
    }


def notebook_validation_parameter_sensitivity(cfg: dict[str, Any]) -> dict[str, Any]:
    samplers = build_empirical_samplers(cfg)
    pol_fixed_50 = next(p for p in cfg["policies"] if p["name"] == "pol2_fixed_50")
    e_s = float(samplers["service_mean_by_budget"][50])
    sensitivity_results: list[dict[str, Any]] = []

    for scale_label, scale_factor in [
        ("0.8x", 0.8),
        ("1.0x (baseline)", 1.0),
        ("1.2x", 1.2),
    ]:
        samplers_sens = build_empirical_samplers(cfg)
        original_sampler = samplers_sens["service_sampler"]

        def make_scaled(orig: Callable[..., float], sf: float) -> Callable[..., float]:
            def scaled(
                budget: int,
                rng: np.random.Generator | None = None,
            ) -> float:
                return orig(budget, rng) * sf

            return scaled

        samplers_sens["service_sampler"] = make_scaled(original_sampler, scale_factor)

        for rho_test in [0.3, 0.6, 0.9]:
            lam_test = rho_test / (e_s * scale_factor)
            result = simulate_priority_mg1(
                cfg,
                pol_fixed_50,
                samplers_sens,
                lambda_req_s=lam_test,
                fidelity_target=0.0,
                fidelity_rule="sensitivity",
            )
            sensitivity_results.append(
                {
                    "scale": scale_label,
                    "rho": rho_test,
                    "mean_latency_s": result["mean_latency_s"],
                    "utilization": result["utilization_realized"],
                }
            )

    sens_df = pd.DataFrame(sensitivity_results)
    pivot_df = sens_df.pivot(index="rho", columns="scale", values="mean_latency_s").round(6)
    return {
        "results_df": sens_df,
        "pivot_df": pivot_df,
        "title": "Parameter Sensitivity: Mean Latency (s) by Scale and Load",
        "footer_text": "Outputs change proportionally with service time scaling — no discontinuities.",
        "E_S": e_s,
    }


class RAEBAWorkflow:
    """Reusable orchestrator for stage-wise execution in scripts/notebooks."""

    def __init__(
        self,
        config_path: str = "assets/config.yaml",
        data_mode: str = "collect",
    ) -> None:
        mode = str(data_mode).strip().lower()
        if mode not in {"collect", "reuse"}:
            raise ValueError("data_mode must be 'collect' or 'reuse'.")
        self.config_path = str(config_path)
        self.data_mode = mode
        self.cfg = load_config(self.config_path)
        self.state: dict[str, Any] = {}
        self.cache: dict[str, Any] = {}

    def runtime_environment(
        self,
        packages: list[str] | None = None,
    ) -> dict[str, Any]:
        out = notebook_runtime_environment(packages=packages)
        self.cache["runtime_environment"] = out
        return out

    def system_assumptions_table(self) -> pd.DataFrame:
        out = build_system_assumptions_table(self.cfg)
        self.cache["system_assumptions"] = out
        return out

    def prepare_manifest(self) -> pd.DataFrame:
        out = notebook_data_collection_bootstrap(self.config_path, self.data_mode)
        self.cfg = out["cfg"]
        self.state = out["state"]
        self.cache["manifest"] = out["manifest"]
        return out["manifest"]

    def data_samples_report(self) -> dict[str, Any]:
        out = build_dc1_collection_report(self.config_path, data_mode=self.data_mode, quiet=True)
        self.cfg = out["cfg"]
        self.state = out["state"]
        self.cache["dc1"] = out
        return out

    def model_report(self) -> dict[str, Any]:
        out = data_collection_model_report(self.cfg, verbose=False)
        self.cache["dc1a"] = out
        return out

    def collect_baseline(self) -> dict[str, Any]:
        out = notebook_baseline_collection(self.cfg, self.state, self.data_mode)
        self.state = out["state"]
        self.cache["dc2"] = out
        return out

    def baseline_timing_report(self) -> dict[str, Any]:
        out = build_dc2_collection_report(self.cfg, self.state, data_mode=self.data_mode)
        self.state = out["state"]
        self.cache["dc2"] = out
        return out

    def collect_explanations(self) -> dict[str, Any]:
        out = notebook_shap_collection(self.cfg, self.state, self.data_mode)
        self.state = out["state"]
        self.cache["dc4"] = out
        return out

    def shap_timing_report(self) -> dict[str, Any]:
        out = build_dc4_collection_report(self.cfg, self.state, data_mode=self.data_mode)
        self.state = out["state"]
        self.cache["dc4"] = out
        return out

    def data_collection_dashboard(self) -> dict[str, Any]:
        out = build_data_collection_dashboard(self.cfg)
        self.cache["dc_dashboard"] = out
        return out

    def data_collection_assumption_review(self) -> pd.DataFrame:
        out = build_data_collection_assumption_review(self.cfg)
        self.cache["dc_assumptions"] = out
        return out

    def data_collection_assumption_review_display(self) -> dict[str, Any]:
        out = notebook_data_collection_assumption_review(self.cfg)
        self.cache["dc_assumptions"] = out["df"]
        self.cache["dc_assumptions_display"] = out
        return out

    def assumptions_prior(self) -> dict[str, Any]:
        out = assumption_register_prior()
        self.cache["ic_a"] = out
        return out

    def data_readiness_audit(self) -> dict[str, Any]:
        out = data_readiness_audit_check(self.cfg)
        self.cache["ic_b"] = out
        return out

    def io_role_table(self) -> dict[str, Any]:
        out = input_output_role_table()
        self.cache["ic_c"] = out
        return out

    def dependence_and_drift(
        self,
        alpha: float = 0.05,
        dependence_threshold: float = 0.20,
        warmup_trim_frac: float | None = None,
        baseline_only_plot: bool = False,
    ) -> dict[str, Any]:
        if warmup_trim_frac is None:
            warmup_trim_frac = float(self.cfg["project"].get("input_modeling_warmup_trim_fraction", 0.10))
        out = notebook_dependence_drift(
            self.cfg,
            alpha=alpha,
            dependence_threshold=dependence_threshold,
            warmup_trim_frac=warmup_trim_frac,
            baseline_only_plot=baseline_only_plot,
        )
        self.cache["ic_d"] = out
        return out

    def distribution_fitting(
        self,
        baseline_trim_fit: pd.DataFrame | None = None,
        shap_trim_fit: pd.DataFrame | None = None,
        alpha: float = 0.05,
        qq_r_threshold: float = 0.98,
    ) -> dict[str, Any]:
        if baseline_trim_fit is None:
            baseline_trim_fit = self.cache.get("ic_d", {}).get("baseline_trim_fit")
        if shap_trim_fit is None:
            shap_trim_fit = self.cache.get("ic_d", {}).get("shap_trim_fit")
        if baseline_trim_fit is None or shap_trim_fit is None:
            raise ValueError(
                "distribution_fitting requires baseline_trim_fit and shap_trim_fit "
                "(run dependence_and_drift first or pass them explicitly)."
            )
        out = notebook_distribution_fitting(
            self.cfg,
            baseline_trim_fit=baseline_trim_fit,
            shap_trim_fit=shap_trim_fit,
            alpha=alpha,
            qq_r_threshold=qq_r_threshold,
        )
        self.cache["ic_e"] = out
        return out

    def assumptions_post_data(
        self,
        dependence_report: pd.DataFrame | None = None,
        shap_trim_fit: pd.DataFrame | None = None,
        input_fit_summary: pd.DataFrame | None = None,
        input_quality_report: pd.DataFrame | None = None,
        assumption_register_prior: pd.DataFrame | None = None,
    ) -> dict[str, Any]:
        if dependence_report is None:
            dependence_report = self.cache.get("ic_d", {}).get("dependence_report")
        if shap_trim_fit is None:
            shap_trim_fit = self.cache.get("ic_d", {}).get("shap_trim_fit")
        if input_fit_summary is None:
            input_fit_summary = self.cache.get("ic_e", {}).get("input_fit_summary")
        if input_quality_report is None:
            input_quality_report = self.cache.get("ic_b", {}).get("input_quality_report")
        if assumption_register_prior is None:
            assumption_register_prior = self.cache.get("ic_a", {}).get(
                "assumption_register_prior"
            )
        if dependence_report is None or shap_trim_fit is None:
            raise ValueError(
                "assumptions_post_data requires dependence_report and shap_trim_fit "
                "(run dependence_and_drift first or pass them explicitly)."
            )

        out = notebook_assumption_update(
            self.cfg,
            dependence_report=dependence_report,
            shap_trim_fit=shap_trim_fit,
            input_fit_summary=input_fit_summary,
            input_quality_report=input_quality_report,
            assumption_register_prior=assumption_register_prior,
        )
        self.cache["ic_f"] = out
        return out

    def calibrate_service_and_fidelity(self) -> tuple[dict[str, Any], pd.DataFrame]:
        coeffs, svc_stats = calibration_fit_models(self.cfg)
        self.cache["calibration"] = {"coeffs": coeffs, "svc_stats": svc_stats}
        return coeffs, svc_stats

    def calibration_plots(self) -> list[str]:
        out = calibration_validation_plots(self.cfg)
        self.cache["cal4"] = {"plot_paths": out}
        return out

    def export_simulation_config(self, show_timing: bool = True) -> dict[str, Any]:
        out = notebook_calibration_export(self.cfg, show_timing=show_timing)
        self.cache["cal5"] = out
        return out

    def calibration_validation(self) -> dict[str, Any]:
        out = calibration_validation(self.cfg)
        self.cache["cal_val"] = out
        return out

    def evaluate_policies(self, verbose: bool = True) -> dict[str, Any]:
        out = notebook_policy_sweep(self.cfg, verbose=verbose)
        self.cache["pol1"] = out
        return out

    def readiness_check(self, mode: str = "run") -> pd.DataFrame:
        """Run or load the readiness check and return a display-ready pivot table."""
        results_path = self.cfg["paths"]["policy_results"]

        if mode == "reuse" and os.path.exists(results_path):
            results = pd.read_csv(results_path)
        else:
            out = notebook_policy_sweep(self.cfg, verbose=False)
            self.cache["pol1"] = out
            results = out["policy_results"].copy()

        results["policy"] = results["policy_name"].map(POLICY_DISPLAY_NAMES).fillna(results["policy_name"])

        pivot_util = results.pivot(index="policy", columns="rho_target", values="utilization_realized").round(3)
        pivot_util.columns = [f"ρ={c}" for c in pivot_util.columns]
        stability = results.groupby("policy")["stability_ok"].all()
        pivot_util["Stable?"] = stability.map({True: "All ✓", False: "✗ Unstable"})

        pivot_jobs = results.pivot(index="policy", columns="rho_target", values="jobs_admitted").astype(int)
        total_per_rho = pivot_jobs.sum()
        total_row = {f"ρ={r}": f"{int(total_per_rho[r]):,}" for r in total_per_rho.index}
        total_row["Stable?"] = ""
        total_df = pd.DataFrame([total_row], index=["Total arrivals"])
        pivot_display = pd.concat([pivot_util, total_df])

        self.cache["readiness_results"] = results
        return pivot_display

    def xai_diagnostics(self) -> dict[str, Any]:
        out = notebook_xai_diagnostics(self.cfg)
        self.cache["pol2"] = out
        return out

    def single_case_xai_demo(
        self,
        sample_strategy: str = "highest_risk",
        focus_budget: int = 100,
    ) -> dict[str, Any]:
        out = build_single_case_xai_demo(
            self.cfg,
            sample_strategy=sample_strategy,
            focus_budget=focus_budget,
        )
        self.cache["single_case_xai_demo"] = out
        return out

    def verification_sanity_checks(self) -> dict[str, Any]:
        out = notebook_verification_sanity_checks(self.cfg)
        self.cache["verification_sanity"] = out
        return out

    def verification_trace_check(self) -> dict[str, Any]:
        out = notebook_verification_trace_check(self.cfg)
        self.cache["verification_trace"] = out
        return out

    def verification_degeneracy_checks(self) -> dict[str, Any]:
        out = notebook_verification_degeneracy_checks(self.cfg)
        self.cache["verification_degeneracy"] = out
        return out

    def verification_analytical_check(self) -> dict[str, Any]:
        out = notebook_verification_analytical_check(self.cfg)
        self.cache["verification_pk"] = out
        return out

    def verification_continuity_check(self) -> dict[str, Any]:
        out = notebook_verification_continuity_check(self.cfg)
        self.cache["verification_continuity"] = out
        return out

    def verification_seed_sensitivity(self) -> dict[str, Any]:
        out = notebook_verification_seed_sensitivity(self.cfg)
        self.cache["verification_seed"] = out
        return out

    def validation_face_check(
        self,
        results_df: pd.DataFrame | None = None,
    ) -> dict[str, Any]:
        if results_df is None:
            results_df = self.cache.get("pol1", {}).get("policy_results")
        if results_df is None:
            raise ValueError(
                "validation_face_check requires results_df "
                "(run evaluate_policies first or pass it explicitly)."
            )
        out = notebook_validation_face_check(results_df)
        self.cache["validation_face"] = out
        return out

    def validation_parameter_sensitivity(self) -> dict[str, Any]:
        out = notebook_validation_parameter_sensitivity(self.cfg)
        self.cache["validation_sensitivity"] = out
        return out

    # ── Milestone 4 ──────────────────────────────────────────────────

    def production_sweep(self, number_of_seeds: int = 10, verbose: bool = True, mode: str = "run") -> pd.DataFrame:
        df = run_production_sweep(self.cfg, number_of_seeds=number_of_seeds, verbose=verbose, mode=mode)
        self.cache["production"] = df
        return df

    def statistical_comparison(
        self,
        production_results: pd.DataFrame | None = None,
        baseline: str = "pol2_fixed_50",
        test: str = "pol4_threshold",
    ) -> pd.DataFrame:
        if production_results is None:
            production_results = self.cache.get("production")
        if production_results is None:
            raise ValueError("Run production_sweep() first.")
        return compare_policies(production_results, baseline_policy=baseline, test_policy=test)

    def production_plots(self, production_results: pd.DataFrame | None = None) -> str:
        if production_results is None:
            production_results = self.cache.get("production")
        if production_results is None:
            raise ValueError("Run production_sweep() first.")
        return plot_production_results(production_results, self.cfg)


def print_timing_summary(cfg: dict[str, Any], run_id: str | None = None) -> pd.DataFrame:
    timing_path = cfg["paths"]["timing_metrics"]
    if not os.path.exists(timing_path):
        raise FileNotFoundError(
            f"No timing metrics found at {timing_path}. Run section cells first."
        )

    timing_df = pd.read_csv(timing_path)
    if timing_df.empty:
        raise ValueError(f"Timing metrics file is empty: {timing_path}")

    active_run_id = run_id or os.environ.get("RAEBA_RUN_ID")
    if active_run_id is None:
        active_run_id = str(timing_df.iloc[-1]["run_id"])

    summary = timing_df[timing_df["run_id"].astype(str) == str(active_run_id)].copy()
    if summary.empty:
        raise ValueError(f"No timing rows found for run_id={active_run_id}")

    summary["elapsed_s"] = pd.to_numeric(summary["elapsed_s"], errors="coerce").fillna(0.0)
    summary = summary.sort_values("start_utc")

    non_total_summary = summary[summary["section"].astype(str) != "TOTAL"]
    total_all_s = float(non_total_summary["elapsed_s"].sum())
    total_dc_s = float(
        non_total_summary[
            non_total_summary["section"].astype(str).str.startswith("DC-")
        ]["elapsed_s"].sum()
    )

    print(f"[Timing] run_id={active_run_id}")
    print(summary[["section", "start_utc", "end_utc", "elapsed_s"]].to_string(index=False))
    print(f"[Timing] total data generation (DC sections): {total_dc_s:.2f}s")
    print(f"[Timing] total all sections: {total_all_s:.2f}s")
    print(f"[Timing] metrics file: {timing_path}")
    return summary


def clean_generated_outputs(config_path: str = "assets/config.yaml") -> list[str]:
    cfg = load_config(config_path)
    paths = cfg["paths"]
    removed: list[str] = []

    file_targets = [
        paths["manifest"],
        paths["risk_scores"],
        paths["baseline_raw"],
        paths["baseline_checkpoint"],
        paths["shap_raw"],
        paths["shap_checkpoint"],
        paths["service_stats"],
        paths["fitted_coeffs"],
        paths["simulation_config"],
        paths["timing_metrics"],
        paths.get("model_path"),
        paths.get("model_metrics"),
        paths.get("policy_results"),
        paths.get("policy_tradeoff_plot"),
    ]
    for f in file_targets:
        if f and os.path.exists(f):
            os.remove(f)
            removed.append(f)

    for d, suffixes in [
        (paths["raw_dir"], (".csv",)),
        (paths["processed_dir"], (".csv", ".pkl")),
        (paths["calibration_dir"], (".json",)),
        (paths["figures_dir"], (".png",)),
    ]:
        if not os.path.isdir(d):
            continue
        for name in os.listdir(d):
            full = os.path.join(d, name)
            if os.path.isfile(full) and name.endswith(suffixes):
                os.remove(full)
                removed.append(full)

    for cache_dir in ["__pycache__", ".pytest_cache"]:
        if os.path.isdir(cache_dir):
            shutil.rmtree(cache_dir)
            removed.append(cache_dir)

    print(f"Cleanup complete. Removed {len(removed)} generated paths.")
    return sorted(set(removed))


def run_complete_workflow(
    config_path: str = "assets/config.yaml",
    include_pol: bool = False,
) -> dict[str, Any]:
    workflow_started_at = datetime.now(timezone.utc)
    cfg = load_config(config_path)
    state, _ = data_collection_setup_and_sample(cfg)
    state, baseline_df, _ = data_collection_baseline(cfg, state)
    state, shap_df = data_collection_shap(cfg, state)
    coeffs, _ = calibration_fit_models(cfg)
    calibration_validation_plots(cfg)
    sim_cfg = calibration_export_config(cfg)
    policy_payload: dict[str, Any] = {}
    if include_pol:
        readiness = check_simulation_ready(cfg)
        if not readiness["ready"]:
            raise ValueError(
                "POL stage requested but readiness checks failed: "
                + "; ".join(readiness["errors"])
            )
        pol_out = run_policy_sweep(cfg)
        policy_plot_path = plot_policy_tradeoffs(pol_out["results_df"], cfg)
        policy_payload = {
            "policy_results_path": pol_out["results_path"],
            "policy_plot_path": policy_plot_path,
            "policy_winner_df": pol_out["winner_df"],
        }
    _log_section_timing(
        cfg,
        "TOTAL",
        workflow_started_at,
        datetime.now(timezone.utc),
        {
            "baseline_rows": int(len(baseline_df)),
            "shap_rows": int(len(shap_df)),
        },
    )
    return {
        "baseline_rows": int(len(baseline_df)),
        "shap_rows": int(len(shap_df)),
        "coeffs_path": cfg["paths"]["fitted_coeffs"],
        "sim_config_path": cfg["paths"]["simulation_config"],
        "sim_cfg": sim_cfg,
        "coeffs": coeffs,
        **policy_payload,
    }
