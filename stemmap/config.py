"""Settings for the complex-map pipeline.

Every setting of design v2 section 6 lives in ``DEFAULTS``. ``make_config`` applies, in order:
the runtime profile, the preset, then the user's overrides; unknown keys are rejected so typos
fail loudly. ``save_run_config`` writes the final settings (plus package versions) to the run folder.

Sources: DECISIONS_20261118.md (sections 1.1-1.13) and colab_complex_map_design_v2_20261120.md.
"""

from __future__ import annotations

import copy
import json
import platform
from importlib import metadata
from pathlib import Path

# --------------------------------------------------------------------------------------------
# Published stem.MAP constants (reproduction preset and reference values)
# --------------------------------------------------------------------------------------------

#: The 13 AutoGluon base models named in the stem.MAP methods (all trained in the saved 0.8.2 predictor).
METHODS_BASE_MODELS = [
    "XGBoost", "LightGBM", "RandomForestGini", "NeuralNetTorch", "NeuralNetFastAI",
    "ExtraTreesGini", "ExtraTreesEntr", "RandomForestEntr", "LightGBMLarge", "CatBoost",
    "KNeighborsUnif", "LightGBMXT", "KNeighborsDist",
]

#: Score thresholds of the published sweep and the share of the >= 0.1 network each one keeps
#: (5,872,639 pairs). New models use the same fractions of their own >= 0.1 network.
PUBLISHED_THRESHOLD_FRACTIONS = {
    0.987: 0.001695, 0.986: 0.005357, 0.985: 0.006929, 0.984: 0.007747, 0.983: 0.008379,
    0.982: 0.009245, 0.981: 0.009782, 0.98: 0.010221, 0.96: 0.014292, 0.95: 0.015810,
    0.93: 0.017770, 0.91: 0.019358, 0.9: 0.020008, 0.8: 0.027324, 0.7: 0.037753,
    0.6: 0.071881, 0.5: 0.153039, 0.4: 0.257044, 0.3: 0.420415, 0.2: 0.657911, 0.1: 1.0,
}

#: Public Google Drive files (folder ``colab_complex_map_starter_files``), verified byte-identical
#: to the originals on /stor (DECISIONS 1.7).
STEMMAP_DRIVE_IDS = {
    "elut": {
        # order = column order of the published feature matrix
        "MES_IEX_mixedbed_20180212": "1kIQB_4lrF66_xyskCPBO6WZD36pS7bQl",  # MES_IEX_mixedbed_20180212.prot_count_mFDRpsm001.elut2
        "Mallam_MES_SEC_RNAse": "1YWCFaVfE2CWclFFBGEilnStLD9Kq1pWY",    # PXD014607_MES_SEC_RNAse_20230516.elut
        "Mallam_MES_control": "1NR_ZRJMJdoaPCPzpya14vBE3NL1GLlh2",      # PXD014607_MES_SEC_control_20230516.elut
    },
    "benchmark": {
        "train_pos": "1F7WVIlmTCXGdAPmtbXetOTYwvsWauObt",   # TRAIN10ksubsetNEG positives (2,800)
        "train_neg": "1mKGH2EGNKei4jMsEaX-UvNQiOnhZ9ZOL",   # TRAIN10ksubsetNEG negatives (10,000)
        "test_pos": "1YPyKQ7MBNVbF9w7lELl7Tbmzm1jMnSSy",    # TEST positives (2,854)
        "test_neg": "188lAw03AHeSKPQ0ayahwEVEJlc-4aWuE",    # TEST negatives (245,315)
    },
    "mapping": "10TAWePJ6tWC3Es4vrc0b6qcrXin2A9Qq",          # inparanoid_mapping_human_mouse_20230828.csv
}

DRIVE_DOWNLOAD_URL = "https://drive.usercontent.google.com/download?id={id}&export=download&confirm=t"

STEMMAP_HF_FEATURE_MATRIX = (
    "https://huggingface.co/datasets/DrewLab/stem.MAP/resolve/main/full/"
    "stem.MAP_all_pairs_full_feature_set_20240815.parquet"
)

HUMAP3_SCORES_URL = "https://humap3.proteincomplexes.org/static/downloads/humap3/humap3_all_ppis_202305.pairsWprob.gz"
CLUSTERONE_JAR_URL = "https://paccanarolab.org/static_content/clusterone/cluster_one-1.0.jar"

#: Published reference values used in reports and checks (design v2 sections 7 and 9).
STEMMAP_REFERENCE = {
    "picks": {
        "ii52": {"threshold": 0.987, "density": 0.35, "overlap": 0.7, "inflation": 7,
                 "precision": 0.93189, "recall": 0.14455, "clusters": 793, "proteins": 2051},
        "ii1058": {"threshold": 0.8, "density": 0.35, "overlap": 0.8, "inflation": 1.2,
                   "precision": 0.35906, "recall": 0.37049, "clusters": 3198, "proteins": 8771},
    },
    "final_map": {"complexes": 3986, "proteins": 8839, "test_precision": 0.44, "test_recall": 0.39},
    "benchmark_counts": {
        "mapped": {"train_pos": 2767, "train_neg": 9753, "test_pos": 2782, "test_neg": 237820},
        "in_matrix": {"train_pos": 2487, "train_neg": 8827, "test_pos": 2519, "test_neg": 216523},
        "train_pos_after_filter": 1452,
    },
    "network_pairs_min_0.1": 5872639,
    "feature_matrix_rows": 96618838,
}

# --------------------------------------------------------------------------------------------
# Defaults (design v2 section 6)
# --------------------------------------------------------------------------------------------

DEFAULTS = {
    # inputs
    "preset": "custom",                 # 'custom' | 'reproduce_stemMAP'
    "elut_files": None,                 # list of paths / URLs / Drive IDs
    "experiment_names": None,           # None = from file names
    "species_taxid": 10090,             # 9606 = human (no ortholog mapping)
    "mapping_file": None,               # optional Group-id,Human_id,<Target>_id file
    "seed_score_filter": False,
    # features
    "min_psms": 2,                      # keep proteins with summed PSMs >= min_psms per experiment
    "poisson_iterations": 100,
    "feature_matrix": None,             # optional pre-built matrix (path or URL)
    # benchmark
    "benchmark_pair_files": None,       # None = hu.MAP 3.0 website files; else {train_pos, train_neg, test_pos, test_neg}
    "benchmark_complex_files": None,    # None = hu.MAP 3.0 website files; else {train, test}
    "n_train_negatives": 10000,         # subsampled in human, before mapping
    "min_avg_corr": 0.1,                # training-positive filter
    # priors
    "prior_replace_fraction": 0.10,     # stratified by label
    "prior_random_range": (1e-6, 9e-6),
    # model
    "base_models": list(METHODS_BASE_MODELS),
    "holdout_frac": 0.1,
    "autogluon_time_limit": None,       # set by runtime profile
    "predict_chunk_rows": None,         # set by runtime profile
    # clustering
    "network_min_score": 0.1,
    "sweep_thresholds": None,           # None = from published fractions
    "clusterone_density": 0.35,
    "clusterone_max_overlap": 0.8,
    "mcl_inflations": [1.2, 2, 5],
    "clustering_combinations": None,    # extra explicit (threshold, density, overlap, inflation)
    "trim2threshold": True,
    "clique_samples": 10000,
    # selection and final map
    "beta_precision": 0.5,
    "beta_recall": 2.0,
    "max_complex_size": 100,
    "id_prefix": "complexmap",
    # compatibility check
    "min_train_positives": 500,
    "good_train_positives": 1000,
    "min_test_positives": 200,
    "override_compatibility": False,
    # run control
    "resume_from": None,                # None | 'model' | 'clustering' | 'final'
    "runtime_profile": "free",          # 'free' | 'pro'
    "input_drive_folder": None,
    "run_folder": None,
    "seed": 42,
}

#: Values that depend on the Colab tier. To be tuned after the Colab timing run (DECISIONS pending item 5).
RUNTIME_PROFILES = {
    "free": {"autogluon_time_limit": 1800, "predict_chunk_rows": 2_000_000},
    "pro": {"autogluon_time_limit": 3600, "predict_chunk_rows": 5_000_000},
}

#: The '†' values of design v2 section 6.
PRESETS = {
    "custom": {},
    "reproduce_stemMAP": {
        "elut_files": [f"drive:{v}" for v in STEMMAP_DRIVE_IDS["elut"].values()],
        "experiment_names": list(STEMMAP_DRIVE_IDS["elut"].keys()),
        "species_taxid": 10090,
        "mapping_file": f"drive:{STEMMAP_DRIVE_IDS['mapping']}",
        "feature_matrix": STEMMAP_HF_FEATURE_MATRIX,
        "benchmark_pair_files": {k: f"drive:{v}" for k, v in STEMMAP_DRIVE_IDS["benchmark"].items()},
        "sweep_thresholds": sorted(PUBLISHED_THRESHOLD_FRACTIONS, reverse=True),
        "mcl_inflations": [1.2, 3, 7],
        "clustering_combinations": [(0.987, 0.35, 0.7, 7)],   # exact ii52
        "id_prefix": "stemMAP",
    },
}

_CHOICES = {
    "preset": set(PRESETS),
    "runtime_profile": set(RUNTIME_PROFILES),
    "resume_from": {None, "model", "clustering", "final"},
}


def make_config(preset: str = "custom", runtime_profile: str = "free", **overrides) -> dict:
    """Return the settings dict: DEFAULTS <- runtime profile <- preset <- overrides."""
    unknown = sorted(set(overrides) - set(DEFAULTS))
    if unknown:
        raise KeyError(f"Unknown setting(s): {unknown}. Valid settings: {sorted(DEFAULTS)}")
    if preset not in PRESETS:
        raise ValueError(f"preset must be one of {sorted(PRESETS)}, got {preset!r}")
    if runtime_profile not in RUNTIME_PROFILES:
        raise ValueError(f"runtime_profile must be one of {sorted(RUNTIME_PROFILES)}, got {runtime_profile!r}")

    cfg = copy.deepcopy(DEFAULTS)
    cfg.update(copy.deepcopy(RUNTIME_PROFILES[runtime_profile]))
    cfg.update(copy.deepcopy(PRESETS[preset]))
    cfg.update(copy.deepcopy(overrides))
    cfg["preset"] = preset
    cfg["runtime_profile"] = runtime_profile
    validate(cfg)
    return cfg


def validate(cfg: dict) -> None:
    """Basic sanity checks; raises ValueError with a clear message."""
    for key, allowed in _CHOICES.items():
        if cfg[key] not in allowed:
            raise ValueError(f"{key} must be one of {sorted(map(str, allowed))}, got {cfg[key]!r}")
    if not (isinstance(cfg["min_psms"], int) and cfg["min_psms"] >= 1):
        raise ValueError("min_psms must be an integer >= 1")
    if not (isinstance(cfg["poisson_iterations"], int) and cfg["poisson_iterations"] >= 1):
        raise ValueError("poisson_iterations must be an integer >= 1")
    if not 0 < cfg["prior_replace_fraction"] < 1:
        raise ValueError("prior_replace_fraction must be between 0 and 1")
    lo, hi = cfg["prior_random_range"]
    if not 0 <= lo < hi:
        raise ValueError("prior_random_range must be (low, high) with 0 <= low < high")
    if not 0 < cfg["holdout_frac"] < 1:
        raise ValueError("holdout_frac must be between 0 and 1")
    if cfg["experiment_names"] is not None and cfg["elut_files"] is not None:
        if len(cfg["experiment_names"]) != len(cfg["elut_files"]):
            raise ValueError("experiment_names must have one name per elution file")
    if cfg["experiment_names"] is not None and len(set(cfg["experiment_names"])) != len(cfg["experiment_names"]):
        raise ValueError("experiment_names must be unique")
    if not cfg["min_train_positives"] <= cfg["good_train_positives"]:
        raise ValueError("min_train_positives must be <= good_train_positives")
    for combo in cfg["clustering_combinations"] or []:
        if len(combo) != 4:
            raise ValueError("each clustering combination is (threshold, density, overlap, inflation)")


def package_versions(names=("stemmap", "protein_complex_maps", "autogluon.tabular", "numpy", "pandas", "scipy", "pyarrow")) -> dict:
    out = {"python": platform.python_version()}
    for n in names:
        try:
            out[n] = metadata.version(n)
        except metadata.PackageNotFoundError:
            out[n] = None
    return out


def save_run_config(cfg: dict, run_folder) -> Path:
    """Write run_config.json (settings + package versions) into the run folder."""
    path = Path(run_folder) / "run_config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"settings": cfg, "versions": package_versions()}
    path.write_text(json.dumps(payload, indent=2, default=str))
    return path


def summary(cfg: dict) -> str:
    """Short human-readable summary for the notebook's config cell."""
    lines = [f"preset={cfg['preset']}  runtime_profile={cfg['runtime_profile']}  seed={cfg['seed']}"]
    n = len(cfg["elut_files"] or [])
    lines.append(f"elution files: {n}  species_taxid: {cfg['species_taxid']}  min_psms: {cfg['min_psms']}  "
                 f"poisson_iterations: {cfg['poisson_iterations']}")
    thr = cfg["sweep_thresholds"]
    lines.append(f"sweep: {'published fractions' if thr is None else f'{len(thr)} thresholds'} x "
                 f"inflations {cfg['mcl_inflations']}  (ClusterOne density {cfg['clusterone_density']}, "
                 f"overlap {cfg['clusterone_max_overlap']})" +
                 (f" + {len(cfg['clustering_combinations'])} extra combination(s)" if cfg["clustering_combinations"] else ""))
    lines.append(f"model: {len(cfg['base_models'])} base models, holdout_frac {cfg['holdout_frac']}, "
                 f"time limit {cfg['autogluon_time_limit']} s")
    return "\n".join(lines)
