import json

import pytest

from stemmap import config


def test_defaults_match_design():
    cfg = config.make_config()
    assert cfg["min_psms"] == 2
    assert cfg["poisson_iterations"] == 100
    assert cfg["clusterone_density"] == 0.35 and cfg["clusterone_max_overlap"] == 0.8
    assert cfg["mcl_inflations"] == [1.2, 2, 5]
    assert cfg["holdout_frac"] == 0.1
    assert len(cfg["base_models"]) == 13
    assert cfg["sweep_thresholds"] is None
    assert cfg["autogluon_time_limit"] == config.RUNTIME_PROFILES["free"]["autogluon_time_limit"]


def test_reproduce_preset():
    cfg = config.make_config(preset="reproduce_stemMAP")
    assert cfg["mcl_inflations"] == [1.2, 3, 7]
    assert cfg["clustering_combinations"] == [(0.987, 0.35, 0.7, 7)]
    assert len(cfg["sweep_thresholds"]) == 21 and cfg["sweep_thresholds"][0] == 0.987
    assert cfg["experiment_names"] == ["MES_IEX_mixedbed_20180212", "Mallam_MES_SEC_RNAse", "Mallam_MES_control"]
    assert len(cfg["elut_files"]) == 3
    assert cfg["id_prefix"] == "stemMAP"
    assert set(cfg["benchmark_pair_files"]) == {"train_pos", "train_neg", "test_pos", "test_neg"}
    assert cfg["benchmark_complex_files"] is None   # website complexes are byte-identical to the 2023 lists


def test_overrides_win_and_presets_are_not_mutated():
    cfg = config.make_config(preset="reproduce_stemMAP", mcl_inflations=[2])
    assert cfg["mcl_inflations"] == [2]
    cfg["base_models"].append("X")
    assert len(config.make_config()["base_models"]) == 13


def test_unknown_setting_rejected():
    with pytest.raises(KeyError):
        config.make_config(min_psm=3)  # typo


@pytest.mark.parametrize("bad", [
    {"min_psms": 0}, {"prior_replace_fraction": 1.5}, {"prior_random_range": (9e-6, 1e-6)},
    {"holdout_frac": 0}, {"resume_from": "features"}, {"clustering_combinations": [(0.9, 0.35)]},
    {"elut_files": ["a", "b"], "experiment_names": ["x"]}, {"experiment_names": ["x", "x"]},
])
def test_validation(bad):
    with pytest.raises(ValueError):
        config.make_config(**bad)


def test_bad_preset_and_profile():
    with pytest.raises(ValueError):
        config.make_config(preset="stemmap")
    with pytest.raises(ValueError):
        config.make_config(runtime_profile="huge")


def test_published_fractions_monotonic():
    thr = sorted(config.PUBLISHED_THRESHOLD_FRACTIONS, reverse=True)
    fr = [config.PUBLISHED_THRESHOLD_FRACTIONS[t] for t in thr]
    assert fr == sorted(fr) and fr[-1] == 1.0 and len(thr) == 21


def test_save_run_config(tmp_path):
    cfg = config.make_config(preset="reproduce_stemMAP")
    p = config.save_run_config(cfg, tmp_path / "run")
    data = json.loads(p.read_text())
    assert data["settings"]["preset"] == "reproduce_stemMAP"
    assert "python" in data["versions"]


def test_summary_runs():
    s = config.summary(config.make_config(preset="reproduce_stemMAP"))
    assert "21 thresholds" in s and "13 base models" in s
