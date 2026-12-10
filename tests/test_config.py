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
    assert cfg["sweep_fractions"] == config.DEFAULT_SWEEP_FRACTIONS and len(cfg["sweep_fractions"]) == 12
    assert cfg["autogluon_time_limit"] == config.RUNTIME_PROFILES["free"]["autogluon_time_limit"]


def test_reproduce_preset():
    cfg = config.make_config(preset="reproduce_stemMAP")
    assert cfg["mcl_inflations"] == [1.2, 3, 7]
    assert cfg["clustering_combinations"] == [{"fraction": 0.001695, "density": 0.35, "overlap": 0.7, "inflation": 7}]
    assert cfg["sweep_thresholds"] is None      # new model -> fractions, not 2024 scores
    assert cfg["sweep_fractions"] == config.DEFAULT_SWEEP_FRACTIONS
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
    {"clustering_combinations": [{"fraction": 0.01, "threshold": 0.9, "density": 0.35, "overlap": 0.8, "inflation": 2}]},
    {"clustering_combinations": [{"fraction": 0.01, "density": 0.35, "overlap": 0.8}]},
    {"sweep_fractions": []}, {"sweep_fractions": [0.5, 1.5]}, {"sweep_thresholds": []},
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


def test_default_sweep_fractions():
    assert config.DEFAULT_SWEEP_SCORES_2024 == [0.987, 0.986, 0.984, 0.98, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.1]
    assert config.DEFAULT_SWEEP_FRACTIONS[0] == 0.001695 and config.DEFAULT_SWEEP_FRACTIONS[-1] == 1.0
    assert config.DEFAULT_SWEEP_FRACTIONS == sorted(config.DEFAULT_SWEEP_FRACTIONS)


def test_explicit_thresholds_and_combinations_accepted():
    cfg = config.make_config(sweep_thresholds=[0.95, 0.9],
                             clustering_combinations=[(0.9, 0.35, 0.8, 2), {"threshold": 0.95, "density": 0.35,
                                                                             "overlap": 0.7, "inflation": 3}])
    assert "2 score thresholds" in config.summary(cfg)


def test_save_run_config(tmp_path):
    cfg = config.make_config(preset="reproduce_stemMAP")
    p = config.save_run_config(cfg, tmp_path / "run")
    data = json.loads(p.read_text())
    assert data["settings"]["preset"] == "reproduce_stemMAP"
    assert "python" in data["versions"]


def test_summary_runs():
    s = config.summary(config.make_config(preset="reproduce_stemMAP"))
    assert "12 network fractions" in s and "13 base models" in s and "1 extra combination" in s


def test_form_empty_fields_keep_preset():
    from stemmap import config
    cfg = config.from_form(preset="reproduce_stemMAP", runtime_profile="free", run_folder=" /tmp/run ",
                           elut_files="", experiment_names="", species_taxid="", mcl_inflations="")
    ref = config.make_config(preset="reproduce_stemMAP", runtime_profile="free", run_folder="/tmp/run")
    assert cfg == ref


def test_form_parsing_lists_numbers_and_own_pairs():
    import pytest
    from stemmap import config
    cfg = config.from_form(run_folder="/tmp/r", elut_files="a.elut, b.elut\nc.elut", experiment_names="a,b,c",
                           species_taxid="9606", min_psms=3, mcl_inflations="1.2, 3,7", resume_from="model",
                           benchmark_source="My own pairs", pairs_are_human=True,
                           train_positives="tp.txt", train_negatives="tn.txt", test_positives="sp.txt", test_negatives="sn.txt")
    assert cfg["elut_files"] == ["a.elut", "b.elut", "c.elut"] and cfg["species_taxid"] == 9606
    assert cfg["mcl_inflations"] == [1.2, 3.0, 7.0] and cfg["min_psms"] == 3 and cfg["resume_from"] == "model"
    assert cfg["benchmark_source"] == "own_pairs" and cfg["pairs_are_human"] is True
    assert cfg["benchmark_pair_files"] == {"train_pos": "tp.txt", "train_neg": "tn.txt", "test_pos": "sp.txt", "test_neg": "sn.txt"}
    with pytest.raises(ValueError, match="missing"):
        config.from_form(run_folder="/tmp/r", benchmark_source="My own pairs", train_positives="tp.txt")
    with pytest.raises(ValueError, match="mcl_inflations"):
        config.from_form(run_folder="/tmp/r", mcl_inflations="1.2, x")
    with pytest.raises(ValueError, match="run_folder"):
        config.from_form(run_folder="  ")
    with pytest.raises(ValueError, match="one name per elution file"):
        config.from_form(run_folder="/tmp/r", elut_files="a,b", experiment_names="a")


def test_form_other_settings_and_feature_matrix():
    import pytest
    from stemmap import config
    cfg = config.from_form(run_folder="/tmp/r", feature_matrix=" m.parquet ", other_settings="{'holdout_frac': 0.2, 'mcl_inflations': [2]}")
    assert cfg["feature_matrix"] == "m.parquet" and cfg["holdout_frac"] == 0.2 and cfg["mcl_inflations"] == [2]
    with pytest.raises(ValueError, match="Python dict"):
        config.from_form(run_folder="/tmp/r", other_settings="holdout_frac=0.2")
    with pytest.raises(KeyError, match="Unknown"):
        config.from_form(run_folder="/tmp/r", other_settings="{'holdout_fraction': 0.2}")


def test_prefilled_form_equals_reproduce_preset():
    from stemmap import config
    d = config.form_defaults()
    cfg = config.from_form(runtime_profile="free", run_folder="/tmp/r", **d)
    assert cfg == config.make_config(preset="reproduce_stemMAP", runtime_profile="free", run_folder="/tmp/r")
    assert not config.uses_stemmap_inputs(cfg)
    custom = config.from_form(runtime_profile="free", run_folder="/tmp/r", **dict(d, preset="custom"))
    assert config.uses_stemmap_inputs(custom)
    assert custom["benchmark_pair_files"] == cfg["benchmark_pair_files"] and custom["benchmark_source"] == "humap3"


def test_humap3_pair_boxes_all_or_none():
    import pytest
    from stemmap import config
    cfg = config.from_form(run_folder="/tmp/r", train_positives="", train_negatives="", test_positives="", test_negatives="")
    assert cfg["benchmark_pair_files"] is None
    with pytest.raises(ValueError, match="all four"):
        config.from_form(run_folder="/tmp/r", train_positives="a.txt")


def test_custom_with_stemmap_feature_matrix_or_mapping_is_stopped():
    import pytest
    from stemmap import config
    d = config.form_defaults()
    own = dict(d, preset="custom", elut_files="/content/drive/MyDrive/x/a.elut", experiment_names="a")
    with pytest.raises(ValueError, match="feature_matrix is still"):
        config.from_form(run_folder="/tmp/r", **own)
    ok = config.from_form(run_folder="/tmp/r", **dict(own, feature_matrix="", mapping_file=""))
    assert ok["feature_matrix"] is None and ok["mapping_file"] is None
    with pytest.raises(ValueError, match="mapping_file is still"):
        config.from_form(run_folder="/tmp/r", **dict(own, feature_matrix="", species_taxid="7227"))
    config.from_form(run_folder="/tmp/r", **dict(own, feature_matrix=""))                      # mouse + mouse mapping: fine
    config.from_form(run_folder="/tmp/r", **dict(d, preset="custom"))                          # all stem.MAP inputs: allowed (warning only)
