import numpy as np
import pandas as pd
import pytest

from stemmap import evaluation as ev, training as tr
from stemmap.config import METHODS_BASE_MODELS
from stemmap.features import PairTable


def featmat(n_rows=7):
    prot = np.array(["a", "b", "c", "d", "e"])
    i, j = np.triu_indices(5, 1)
    i, j = i[:n_rows].astype(np.int32), j[:n_rows].astype(np.int32)
    rng = np.random.default_rng(1)
    vals = pd.DataFrame({"pearsonR_x": rng.random(n_rows, dtype=np.float32), "humap3_pearsonR_x": rng.random(n_rows, dtype=np.float32),
                         "other": np.zeros(n_rows, np.float32)})
    return PairTable(prot, i, j, vals)


def test_feature_columns_and_training_table():
    fm = featmat()
    assert tr.feature_columns(["pearsonR_a", "humap3_pearsonR_a", "ID", "label", "other"]) == ["pearsonR_a", "humap3_pearsonR_a"]
    t = tr.training_table(fm, [4, 0], [1, -1])
    assert list(t.columns) == ["pearsonR_x", "humap3_pearsonR_x", tr.LABEL]
    assert list(t.index) == [4, 0] and list(t[tr.LABEL]) == [1, -1]
    assert t.loc[4, "pearsonR_x"] == fm.values.loc[4, "pearsonR_x"]


class FakePredictor:
    """predict_proba returns P(1) = pearsonR_x; records the chunk sizes it was called with."""
    def __init__(self):
        self.calls = []

    def predict_proba(self, X):
        self.calls.append(len(X))
        p = X["pearsonR_x"].to_numpy()
        return pd.DataFrame({-1: 1 - p, 1: p}, index=X.index)


def test_predict_in_chunks_matches_one_shot():
    fm = featmat()
    fp = FakePredictor()
    out = tr.predict_in_chunks(fp, fm, chunk_rows=3, progress=False)
    assert fp.calls == [3, 3, 1] and out.dtype == np.float32
    np.testing.assert_array_equal(out, fm.values["pearsonR_x"].to_numpy())


def test_write_pairs_wprob(tmp_path):
    fm = featmat(4)                       # pairs a-b, a-c, a-d, a-e
    scores = np.float32([0.2, 0.9, 0.05, 0.9])
    p = tmp_path / "x.pairsWprob"
    assert tr.write_pairs_wprob(fm, scores, p, chunk_rows=2) == 4
    lines = [l.split("\t") for l in p.read_text().splitlines()]
    assert [l[:2] for l in lines] == [["a", "c"], ["a", "e"], ["a", "b"], ["a", "d"]]   # descending, ties stable
    assert float(lines[0][2]) == pytest.approx(0.9, abs=1e-6)
    assert tr.write_pairs_wprob(fm, scores, p, min_score=0.1) == 3
    assert len(p.read_text().splitlines()) == 3


def test_complete_test_scores_counts_noise_and_seed():
    s = np.array([0.5, 0.0, 0.9]); y = np.array([1, -1, -1])
    lab, sc = ev.complete_test_scores(s, y, 2, 3, np.random.default_rng(7))
    assert list(lab) == [1, -1, -1, 1, 1, -1, -1, -1]
    d = sc - np.r_[s, np.zeros(5)]
    assert ((d >= 0) & (d < 1e-6)).all() and len(np.unique(sc)) == 8       # noise breaks the ties of the zeros
    lab2, sc2 = ev.complete_test_scores(s, y, 2, 3, np.random.default_rng(7))
    np.testing.assert_array_equal(sc, sc2)
    _, sc3 = ev.complete_test_scores(s, y, 2, 3, np.random.default_rng(7), tiny_noise=False)
    np.testing.assert_array_equal(sc3, np.r_[s, np.zeros(5)])


def test_pr_curve_against_sklearn_and_markers():
    from sklearn.metrics import average_precision_score, precision_recall_curve
    y = np.array([1, 1, -1, 1, -1, -1, 1, -1])
    s = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2])
    c = ev.pr_curve(y, s, precision_markers=(1.0, 0.75, 0.5))
    p, r, t = precision_recall_curve(y, s, pos_label=1)
    np.testing.assert_array_equal(c["precision"], p)
    assert c["average_precision"] == pytest.approx(average_precision_score(y, s, pos_label=1))
    assert c["n_pos"] == 4 and c["n_neg"] == 4
    m = c["markers"].set_index("precision_marker")
    # precision 1.0 first reached at threshold 0.9 (recall 0.5 also at 0.8; argmin returns the first index = lowest threshold)
    assert m.loc[1.0, "closest_precision"] == 1.0 and m.loc[1.0, "threshold"] == pytest.approx(0.8)
    assert m.loc[1.0, "recall"] == pytest.approx(0.5)
    assert m.loc[0.75, "closest_precision"] == pytest.approx(0.75) and m.loc[0.75, "recall"] == pytest.approx(0.75)
    assert ev.pr_curve(np.array([1, -1]), np.array([0.9, 0.1]))["average_precision"] == 1.0


def test_methods_hyperparameters_cover_13_models():
    assert len(METHODS_BASE_MODELS) == 13 and len(set(METHODS_BASE_MODELS)) == 13
    n_configs = sum(len(v) if isinstance(v, list) else 1 for v in tr.METHODS_HYPERPARAMETERS.values())
    assert n_configs == 13
    assert set(tr.MODEL_CONFIGS) == set(METHODS_BASE_MODELS)


def test_hyperparameters_for_subset_and_unknown():
    hp = tr.hyperparameters_for(["LightGBM", "LightGBMXT", "KNeighborsDist"])
    assert set(hp) == {"GBM", "KNN"} and len(hp["GBM"]) == 2 and hp["KNN"][0]["weights"] == "distance"
    with pytest.raises(ValueError, match="unknown base models"):
        tr.hyperparameters_for(["LightGBM", "RandomForest"])


@pytest.mark.slow
def test_autogluon_trains_exactly_the_13_models(tmp_path):
    pytest.importorskip("autogluon.tabular")
    rng = np.random.default_rng(0)
    n = 400
    X = pd.DataFrame(rng.random((n, 2)), columns=["pearsonR_x", "humap3_pearsonR_x"])
    X[tr.LABEL] = np.where(X.pearsonR_x + 0.3 * rng.random(n) > 0.6, 1, -1)
    s = tr.summary(tr.train(X, tmp_path / "ag", verbosity=0))
    assert s["base_models_missing"] == [] and sorted(s["base_models_trained"]) == sorted(METHODS_BASE_MODELS)
    assert s["n_val_rows"] == 40 and s["n_train_rows"] == 360
    assert s["best_model"] in set(s["leaderboard"]["model"])
    assert s["ensemble_weights"] and abs(sum(s["ensemble_weights"].values()) - 1) < 1e-6
