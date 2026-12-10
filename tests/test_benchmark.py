import numpy as np
import pandas as pd

from stemmap import benchmark as bm
from stemmap.features import PairTable


def featmat():
    prot = np.array(["a", "b", "c", "d", "e"])
    i = np.array([0, 0, 1, 2, 3, 0], np.int32); j = np.array([1, 2, 2, 3, 4, 4], np.int32)
    vals = pd.DataFrame({"pearsonR_x": np.float32([0.5, 0.0, 0.3, 0.05, 0.9, 0.2]),
                         "pearsonR_y": np.float32([0.3, 0.0, 0.0, 0.05, 0.9, 0.0])})
    return PairTable(prot, i, j, vals)


def pairs(*ps):
    return pd.DataFrame(ps, columns=["id1", "id2"])


MAP = {"A": "a", "B": "b", "C": "c", "D": "d", "E": "e"}   # 'X' unmapped


def test_build_counts_filter_and_rows():
    lists = {"train_pos": pairs(("A", "B"), ("C", "D"), ("X", "A"), ("B", "A")),   # B-A duplicate of A-B
             "train_neg": pairs(("A", "C"), ("B", "C")),
             "test_pos": pairs(("D", "E")),
             "test_neg": pairs(("A", "E"), ("A", "D"))}                          # A-D not in matrix
    b = bm.build(lists, MAP, featmat(), min_avg_corr=0.1, seed=0)
    c = b.counts
    assert c.loc["input (human)"].tolist() == [4, 2, 1, 2]
    assert c.loc["mapped to target"].tolist() == [3, 2, 1, 2]
    assert c.loc["after overlap handling"].tolist() == [2, 2, 1, 2]
    assert c.loc["in feature matrix"].tolist() == [2, 2, 1, 1]
    # C-D avg = 0.05 < 0.1 -> dropped; A-B avg 0.4 kept
    assert c.iloc[-1].tolist() == [1, 2, 1, 1]
    fm = featmat()
    got = {(fm.proteins[fm.i[r]], fm.proteins[fm.j[r]], l) for r, l in zip(b.train_rows, b.train_labels)}
    assert got == {("a", "b", 1), ("a", "c", -1), ("b", "c", -1)}


def test_overlaps():
    lists = {"train_pos": pairs(("A", "B"), ("A", "C")), "train_neg": pairs(("B", "C")),
             "test_pos": pairs(("A", "B")), "test_neg": pairs(("A", "C"))}          # A-B in both pos sets; A-C pos & neg
    b = bm.build(lists, MAP, featmat(), min_avg_corr=-1, seed=1)
    ov = b.counts.attrs["overlap"]
    assert ov["label_conflicts_dropped"] == 1 and ov["positives_in_train_and_test"] == 1
    after = b.counts.loc["after overlap handling"]
    assert after["train_pos"] + after["test_pos"] == 1 and after["test_neg"] == 0


def test_negative_subsampling():
    neg = pairs(*[("A", "B")] * 5)
    lists = {"train_pos": pairs(("A", "B")), "train_neg": neg, "test_pos": pairs(("D", "E")), "test_neg": pairs(("A", "E"))}
    b = bm.build(lists, MAP, featmat(), n_train_negatives=3, seed=0, min_avg_corr=-1)
    assert b.counts.loc["after negative subsampling", "train_neg"] == 3


def test_complexes_and_kept_fraction(tmp_path):
    p = tmp_path / "cx.txt"; p.write_text("A B C\nA X\n")
    cx = bm.load_complexes(p)
    m, counts = bm.map_benchmark_complexes({"train": cx}, MAP)
    assert m["train"] == [["a", "b", "c"]] and counts.loc["train"].tolist() == [2, 1]
    kf = bm.kept_fraction_table(pd.DataFrame({"avg_corr": [0.0, 0.2, 0.4], "label": [1, 1, -1]}), cutoffs=[0.0, 0.1])
    assert kf.positives_kept.tolist() == [2, 1] and kf.negatives_above.tolist() == [1, 1]


def test_remove_humap3_overlap_both_directions_unordered():
    hu = {"train_pos": pairs(("A", "B")), "train_neg": pairs(("C", "D")),     # hu.MAP3 train: a-b, c-d
          "test_pos": pairs(("E", "A")), "test_neg": pairs(("B", "C"))}       # hu.MAP3 test:  a-e, b-c
    keys = bm.humap3_pair_keys(hu, MAP)
    assert keys == {"train": {("a", "b"), ("c", "d")}, "test": {("a", "e"), ("b", "c")}}
    own = {"train_pos": pairs(("a", "e"), ("a", "b")),   # a-e is hu.MAP3 test -> removed; a-b (hu train) kept
           "train_neg": pairs(("c", "b")),               # b-c (reversed) hu.MAP3 test neg -> removed
           "test_pos": pairs(("b", "a"), ("d", "e")),    # a-b hu.MAP3 train -> removed
           "test_neg": pairs(("d", "c"), ("a", "e"))}    # c-d hu.MAP3 train neg -> removed; a-e (hu test) kept
    out, rep = bm.remove_humap3_overlap(own, keys)
    assert rep["removed"].tolist() == [1, 1, 1, 1] and rep["kept"].tolist() == [1, 0, 1, 1]
    assert set(zip(out["train_pos"].id1, out["train_pos"].id2)) == {("a", "b")}
    assert set(zip(out["test_neg"].id1, out["test_neg"].id2)) == {("a", "e")}


def test_build_own_pairs_no_mapping_with_humap3_overlap():
    own = {"train_pos": pairs(("a", "b"), ("d", "e")), "train_neg": pairs(("a", "c"), ("b", "c")),
           "test_pos": pairs(("d", "e")), "test_neg": pairs(("a", "e"))}
    keys = {"train": {("a", "e")}, "test": {("b", "c")}}   # own test a-e and own train b-c are removed
    b = bm.build(own, None, featmat(), min_avg_corr=-1, seed=0, humap3_keys=keys)
    c = b.counts
    assert list(c.index[:2]) == ["input", "after negative subsampling"]
    assert "mapped to target" not in c.index
    assert c.loc["after removing hu.MAP 3.0 overlap"].tolist() == [2, 1, 1, 0]
    assert c.attrs["humap3_overlap"]["removed"].sum() == 2
    # d-e in train_pos and test_pos -> overlap handling keeps it in one of them
    after = c.loc["after overlap handling"]
    assert after["train_pos"] + after["test_pos"] == 2
