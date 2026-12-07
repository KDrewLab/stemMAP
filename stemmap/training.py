"""AutoGluon training and chunked prediction (design v2 section 5.2, DECISIONS 1.4).

Published model: ``TabularPredictor(label='IntAct_label', eval_metric='balanced_accuracy').fit(train)`` with AutoGluon
0.8.2 defaults, which trained the 13 base models named in the methods on a 10 % automatic holdout (9,251 + 1,028 rows).
Here the 13 base models and ``holdout_frac=0.1`` are passed explicitly, so a newer AutoGluon cannot silently change them.
Features are the ``pearsonR_*`` and ``humap3_*`` columns; pair IDs are never features.
"""

from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import METHODS_BASE_MODELS
from .features import PairTable

LABEL = "label"

#: AutoGluon model key and config for each base model of the methods (AutoGluon's 'default' model set;
#: checked to produce exactly these names with AutoGluon 1.1.1, B5.1, and 1.6.3).
_RF_XT_ARGS = {"problem_types": ["binary", "multiclass"]}
#: LightGBMLarge written out in full: AutoGluon >= 1.3 rejects the old "GBMLarge" string shorthand. Values are AutoGluon
#: 1.6.3's own 'default' config; the 2024 model (AutoGluon 0.8.2) used min_data_in_leaf=5 for binary labels instead of 3.
_GBM_LARGE = {"learning_rate": 0.03, "num_leaves": 128, "feature_fraction": 0.9, "min_data_in_leaf": 3,
              "ag_args": {"name_suffix": "Large", "priority": 0, "hyperparameter_tune_kwargs": None}}
MODEL_CONFIGS = {
    "NeuralNetTorch": ("NN_TORCH", {}),
    "LightGBMXT": ("GBM", {"extra_trees": True, "ag_args": {"name_suffix": "XT"}}),
    "LightGBM": ("GBM", {}),
    "LightGBMLarge": ("GBM", _GBM_LARGE),
    "CatBoost": ("CAT", {}),
    "XGBoost": ("XGB", {}),
    "NeuralNetFastAI": ("FASTAI", {}),
    "RandomForestGini": ("RF", {"criterion": "gini", "ag_args": {"name_suffix": "Gini", **_RF_XT_ARGS}}),
    "RandomForestEntr": ("RF", {"criterion": "entropy", "ag_args": {"name_suffix": "Entr", **_RF_XT_ARGS}}),
    "ExtraTreesGini": ("XT", {"criterion": "gini", "ag_args": {"name_suffix": "Gini", **_RF_XT_ARGS}}),
    "ExtraTreesEntr": ("XT", {"criterion": "entropy", "ag_args": {"name_suffix": "Entr", **_RF_XT_ARGS}}),
    "KNeighborsUnif": ("KNN", {"weights": "uniform", "ag_args": {"name_suffix": "Unif"}}),
    "KNeighborsDist": ("KNN", {"weights": "distance", "ag_args": {"name_suffix": "Dist"}}),
}


def hyperparameters_for(base_models) -> dict:
    """AutoGluon ``hyperparameters`` that train exactly the named base models (names as in the leaderboard)."""
    unknown = [m for m in base_models if m not in MODEL_CONFIGS]
    if unknown:
        raise ValueError(f"unknown base models {unknown}; choose from {list(MODEL_CONFIGS)}")
    hp = {}
    for m in base_models:
        key, conf = MODEL_CONFIGS[m]
        hp.setdefault(key, []).append(conf)
    return hp


#: The 13 base models of the methods.
METHODS_HYPERPARAMETERS = hyperparameters_for(METHODS_BASE_MODELS)


def feature_columns(columns) -> list:
    return [c for c in columns if c.startswith("pearsonR_") or c.startswith("humap3_")]


def training_table(featmat: PairTable, rows, labels) -> pd.DataFrame:
    """Feature rows of the labelled pairs + ``label`` (1 / -1). Index = row index in the feature matrix."""
    cols = feature_columns(featmat.values.columns)
    df = featmat.values.iloc[np.asarray(rows)][cols].copy()
    df[LABEL] = np.asarray(labels)
    return df


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def _autogluon_major_minor() -> tuple:
    import autogluon.core
    return tuple(int(x) for x in autogluon.core.__version__.split(".")[:2])


def train(train_df: pd.DataFrame, path, *, seed: int = 42, time_limit=None, holdout_frac: float = 0.1,
          hyperparameters=None, verbosity: int = 2, require_all_models: bool = True):
    """Fit a new TabularPredictor (balanced accuracy, 13 explicit base models, 10 % holdout).

    AutoGluon skips a base model that fails (e.g. a library mismatch) and carries on; with ``require_all_models`` a
    missing model raises ``RuntimeError`` instead (the predictor stays saved at ``path`` for inspection).
    """
    from autogluon.tabular import TabularPredictor

    set_seeds(seed)
    predictor = TabularPredictor(label=LABEL, eval_metric="balanced_accuracy", path=str(path), verbosity=verbosity)
    t0 = time.time()
    fit_kw = {}
    if _autogluon_major_minor() >= (1, 1):
        # AutoGluon >= 1.1 tunes the 0.5 decision threshold for balanced accuracy by default; stem.MAP uses probabilities
        # (network scores), and the 2024 model used 0.5, so keep it fixed. Scores / PR curves are unaffected either way.
        fit_kw["calibrate_decision_threshold"] = False
    predictor.fit(train_df, hyperparameters=hyperparameters or METHODS_HYPERPARAMETERS,
                  holdout_frac=holdout_frac, time_limit=time_limit, **fit_kw)
    predictor.fit_seconds_ = time.time() - t0
    if require_all_models and hyperparameters is None:
        names = predictor.model_names() if hasattr(predictor, "model_names") else predictor.get_model_names()  # >=1.0 / 0.8
        missing = sorted(set(METHODS_BASE_MODELS) - set(names))
        if missing:
            raise RuntimeError(f"base models failed to train: {missing}; see the AutoGluon log above "
                               f"(predictor saved at {path})")
    return predictor


def load(path):
    """Load a saved TabularPredictor (to resume, or to score with an earlier model)."""
    from autogluon.tabular import TabularPredictor
    return TabularPredictor.load(str(path))


def best_model(predictor) -> str:
    """Name of the model used for prediction (``model_best`` in AutoGluon >= 1.0, ``get_model_best()`` in 0.8)."""
    return predictor.model_best if hasattr(type(predictor), "model_best") else predictor.get_model_best()


def summary(predictor) -> dict:
    """Leaderboard, trained/failed base models and ensemble weights."""
    lb = predictor.leaderboard(silent=True)
    trained = set(lb["model"])
    base = [m for m in METHODS_BASE_MODELS if m in trained]
    missing = [m for m in METHODS_BASE_MODELS if m not in trained]
    best = best_model(predictor)
    weights = {}
    try:        # {base model: weight}; private API, same in AutoGluon 0.8.2, 1.1.1 and 1.6.3
        weights = dict(predictor._trainer.load_model(best)._get_model_weights())
    except Exception as e:      # internals may change in later versions; report rather than fail
        weights = {"unavailable": str(e)}
    info = predictor.info() if hasattr(predictor, "info") else {}
    return {"leaderboard": lb, "base_models_trained": base, "base_models_missing": missing, "best_model": best,
            "ensemble_weights": {k: float(v) for k, v in weights.items() if isinstance(v, (int, float, np.floating))},
            "n_train_rows": info.get("num_rows_train"), "n_val_rows": info.get("num_rows_val"),
            "autogluon_version": info.get("version")}


def predict_positive_proba(predictor, X: pd.DataFrame) -> np.ndarray:
    proba = predictor.predict_proba(X)
    return proba[1].to_numpy(dtype=np.float32) if 1 in proba.columns else proba.iloc[:, -1].to_numpy(dtype=np.float32)


def predict_in_chunks(predictor, featmat: PairTable, chunk_rows: int = 2_000_000, progress: bool = True) -> np.ndarray:
    """Positive-class probability for every pair of the feature matrix (float32), chunk by chunk."""
    cols = feature_columns(featmat.values.columns)
    out = np.empty(len(featmat), dtype=np.float32)
    t0 = time.time()
    for start in range(0, len(featmat), chunk_rows):
        stop = min(start + chunk_rows, len(featmat))
        out[start:stop] = predict_positive_proba(predictor, featmat.values.iloc[start:stop][cols])
        if progress:
            done = stop / len(featmat)
            print(f"  predicted {stop:,} / {len(featmat):,} pairs ({done:.0%}, {time.time() - t0:.0f} s)", flush=True)
    return out


def write_pairs_wprob(featmat: PairTable, scores: np.ndarray, path, min_score: float | None = None,
                      chunk_rows: int = 5_000_000) -> int:
    """Write ``ID1<TAB>ID2<TAB>score`` sorted by score (descending); optionally only scores >= ``min_score``."""
    order = np.argsort(-scores, kind="stable")
    if min_score is not None:
        order = order[scores[order] >= min_score]
    with open(path, "w") as fh:
        for start in range(0, len(order), chunk_rows):
            idx = order[start:start + chunk_rows]
            df = pd.DataFrame({"a": featmat.proteins[featmat.i[idx]], "b": featmat.proteins[featmat.j[idx]],
                               "s": scores[idx].astype(np.float64)})
            df.to_csv(fh, sep="\t", header=False, index=False, float_format="%.7g")
    return int(len(order))
