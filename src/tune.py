from __future__ import annotations

import copy
import csv
import math
import random
from itertools import product
from pathlib import Path
from typing import Any, List, Tuple

import yaml

from .train import train_for_tuning


_PARAM_MAP: dict[str, tuple[str, ...]] = {
    "lr": ("training", "lr"),
    "hidden_dims": ("model", "hidden_dims"),
    "dropout": ("model", "dropout"),
    "optimizer": ("training", "optimizer"),
    "batch_size": ("data", "batch_size"),
    "activation": ("model", "activation"),
    "batch_norm": ("model", "batch_norm"),
}


def _apply_hparams(base_cfg: dict, hparams: dict) -> dict:
    cfg = copy.deepcopy(base_cfg)
    for param, value in hparams.items():
        keys = _PARAM_MAP[param]
        d = cfg
        for k in keys[:-1]:
            d = d[k]
        d[keys[-1]] = value
    cfg["training"]["epochs"] = base_cfg["tuning"]["epochs_per_trial"]
    return cfg


def _evaluate(hparams: dict, base_cfg: dict) -> float:
    cfg = _apply_hparams(base_cfg, hparams)
    return train_for_tuning(cfg)


def _tune_optuna(cfg: dict) -> Tuple[dict, List[dict]]:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    t_cfg = cfg["tuning"]
    ss = t_cfg["search_space"]
    trial_hparams: dict[int, dict] = {}

    def objective(trial: optuna.Trial) -> float:
        hparams: dict[str, Any] = {}
        for param, spec in ss.items():
            if spec["type"] == "categorical":
                choices = spec["choices"]
                if param == "hidden_dims":
                    idx = trial.suggest_int(f"{param}_idx", 0, len(choices) - 1)
                    hparams[param] = choices[idx]
                else:
                    hparams[param] = trial.suggest_categorical(param, choices)
            elif spec["type"] == "float":
                hparams[param] = trial.suggest_float(
                    param, spec["low"], spec["high"], log=spec.get("log", False)
                )
            elif spec["type"] == "int":
                hparams[param] = trial.suggest_int(param, spec["low"], spec["high"])
        trial_hparams[trial.number] = hparams
        return _evaluate(hparams, cfg)

    study = optuna.create_study(
        direction="maximize", storage=t_cfg.get("storage") or None
    )
    study.optimize(objective, n_trials=t_cfg["n_trials"], show_progress_bar=True)

    best = trial_hparams[study.best_trial.number]
    trials = [
        {**trial_hparams[t.number], "val_acc": t.value}
        for t in study.trials
        if t.number in trial_hparams
    ]
    return best, trials


def _sample_from_spec(spec: dict, rng: random.Random) -> Any:
    if spec["type"] == "categorical":
        return rng.choice(spec["choices"])
    if spec["type"] == "float":
        lo, hi = spec["low"], spec["high"]
        if spec.get("log", False):
            return math.exp(rng.uniform(math.log(lo), math.log(hi)))
        return rng.uniform(lo, hi)
    if spec["type"] == "int":
        return rng.randint(spec["low"], spec["high"])
    raise ValueError(f"Unknown param type: {spec['type']!r}")


def _tune_random(cfg: dict) -> Tuple[dict, List[dict]]:
    t_cfg = cfg["tuning"]
    rng = random.Random(cfg["seed"])
    best_acc, best_hparams = 0.0, {}
    trials: List[dict] = []

    for i in range(t_cfg["n_trials"]):
        hparams = {p: _sample_from_spec(spec, rng) for p, spec in t_cfg["search_space"].items()}
        acc = _evaluate(hparams, cfg)
        print(f"Trial {i + 1}/{t_cfg['n_trials']} | val_acc={acc:.4%} | {hparams}")
        trials.append({**hparams, "val_acc": acc})
        if acc > best_acc:
            best_acc, best_hparams = acc, hparams

    return best_hparams, trials


def _tune_grid(cfg: dict) -> Tuple[dict, List[dict]]:
    t_cfg = cfg["tuning"]
    ss = t_cfg["search_space"]
    categorical = {p: spec["choices"] for p, spec in ss.items() if spec["type"] == "categorical"}
    if not categorical:
        raise ValueError("Grid search requires at least one categorical param in search_space")

    param_names = list(categorical.keys())
    all_combos = list(product(*[categorical[p] for p in param_names]))
    combos = all_combos[: t_cfg["n_trials"]]

    best_acc, best_hparams = 0.0, {}
    trials: List[dict] = []

    for i, combo in enumerate(combos):
        hparams = dict(zip(param_names, combo))
        acc = _evaluate(hparams, cfg)
        print(f"Trial {i + 1}/{len(combos)} | val_acc={acc:.4%} | {hparams}")
        trials.append({**hparams, "val_acc": acc})
        if acc > best_acc:
            best_acc, best_hparams = acc, hparams

    return best_hparams, trials


def tune(cfg: dict) -> dict:
    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    strategy = cfg["tuning"]["strategy"]
    print(f"Hyperparameter search | strategy={strategy} | n_trials={cfg['tuning']['n_trials']}")

    if strategy == "optuna":
        best_hparams, trials = _tune_optuna(cfg)
    elif strategy == "random":
        best_hparams, trials = _tune_random(cfg)
    elif strategy == "grid":
        best_hparams, trials = _tune_grid(cfg)
    else:
        raise ValueError(f"Unknown tuning strategy: {strategy!r}")

    if trials:
        with open(results_dir / "tuning_log.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(trials[0].keys()))
            writer.writeheader()
            writer.writerows(trials)

    with open(results_dir / "best_hparams.yaml", "w") as f:
        yaml.dump(best_hparams, f, default_flow_style=False)

    print(f"Best hparams: {best_hparams}")
    print(f"Saved to results/best_hparams.yaml")
    return best_hparams
