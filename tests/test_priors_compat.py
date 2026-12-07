import numpy as np
import pandas as pd
import pytest

from stemmap import priors, compatibility as comp
from stemmap.features import PairTable


def featmat():
    prot = np.array(["a", "b", "c", "d"])
    i = np.array([0, 0, 1, 2], np.int32); j = np.array([1, 2, 2, 3], np.int32)
    return PairTable(prot, i, j, pd.DataFrame({"pearsonR_x": np.float32([0.5, 0.0, -0.25, 0.1234]),
                                               "pearsonR_y": np.float32([0.2, 0.3, 0.0, 0.0])}))


def test_load_and_add_priors(tmp_path):
    p = tmp_path / "humap.pairsWprob"
    # human IDs; B-A listed twice (keep max); X unmapped; D-E: E not in matrix
    p.write_text("A\tB\t0.9\nB\tA\t0.95\nA\tC\t0.5\nX\tA\t0.7\nC\tD\t0.0\nD\tE\t0.8\n")
    mapping = {"A": "a", "B": "b", "C": "c", "D": "d", "E": "e"}
    fm = featmat()
    ms = priors.load_mapped_scores(p, mapping, fm)
    assert ms.counts == {"humap3_pairs": 6, "both_proteins_mapped": 5, "both_in_feature_matrix_proteins": 4, "duplicate_pairs_dropped": 1}
    cov = priors.add_prior_features(fm, ms, np.random.default_rng(0))
    assert cov["pairs_with_humap3_score"] == 3 and cov["pairs_random_fill"] == 1   # b-c has no score
    v = fm.values
    np.testing.assert_allclose(v.humap3_pearsonR_x[[0, 1, 3]], np.float32([0.5 * 0.95, 0.0, 0.0]), rtol=1e-6)
    np.testing.assert_allclose(v.humap3_pearsonR_y[[0, 1]], np.float32([0.2 * 0.95, 0.3 * 0.5]), rtol=1e-6)
    r = v.loc[2, ["humap3_pearsonR_x", "humap3_pearsonR_y"]].to_numpy()
    assert ((r >= 1e-6) & (r <= 9e-6)).all() and r[0] != r[1]                     # independent draws per cell


def test_replace_training_priors_stratified():
    n_pos, n_neg = 1452, 8827
    df = pd.DataFrame({"pearsonR_x": np.zeros(n_pos + n_neg, np.float32), "humap3_pearsonR_x": np.ones(n_pos + n_neg, np.float32),
                       "humap3_pearsonR_y": np.ones(n_pos + n_neg, np.float32)})
    labels = np.r_[np.ones(n_pos), -np.ones(n_neg)]
    out, rep = priors.replace_training_priors(df, labels, np.random.default_rng(1))
    assert rep[:n_pos].sum() == 145 and rep[n_pos:].sum() == 883          # 1,028 as published
    assert (out.loc[rep, ["humap3_pearsonR_x", "humap3_pearsonR_y"]] <= 9e-6).all().all()
    assert (out.loc[~rep, "humap3_pearsonR_x"] == 1).all() and (out.pearsonR_x == 0).all()


def _counts(pos, test_pos=2519):
    idx = ["in feature matrix", "training positives avg corr >= 0.1"]
    return pd.DataFrame({"train_pos": [pos + 100, pos], "train_neg": [8827, 8827], "test_pos": [test_pos, test_pos],
                         "test_neg": [9, 9]}, index=idx)


@pytest.mark.parametrize("pos,verdict", [(1452, "good"), (800, "reduced"), (499, "poor")])
def test_verdicts(pos, verdict):
    cx = pd.DataFrame({"input": [434, 432], "mapped": [378, 378]}, index=["train", "test"])
    rep = comp.assess(species_taxid=10090, n_proteins=100, n_proteins_with_ortholog=90, n_pairs=1000,
                      prior_coverage={"share_with_score": 0.2}, bench_counts=_counts(pos), complex_counts=cx)
    assert rep["verdict"] == verdict
    if verdict == "poor":
        with pytest.raises(comp.IncompatibleData):
            comp.check(rep)
        comp.check(rep, override=True)
    assert "stem.MAP (mouse)" in comp.report_table(rep).columns


def test_test_positive_warning():
    cx = pd.DataFrame({"input": [1, 1], "mapped": [1, 1]}, index=["train", "test"])
    rep = comp.assess(species_taxid=7955, n_proteins=10, n_proteins_with_ortholog=5, n_pairs=45, prior_coverage={},
                      bench_counts=_counts(1500, test_pos=50), complex_counts=cx, mammal=False)
    assert len(rep["warnings"]) == 2
