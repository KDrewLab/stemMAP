import numpy as np
import pandas as pd
import pytest

from stemmap import elut, features


def toy(seed=0, n=8, f=12):
    rng = np.random.RandomState(seed)
    df = pd.DataFrame(rng.poisson(3, size=(n, f)).astype(float),
                      index=[f"P{k}" for k in [5, 1, 7, 3, 0, 6, 2, 4][:n]],
                      columns=[f"f{c}" for c in range(f)])
    df.iloc[0] = 0.0
    df.iloc[0, 0] = 1.0     # summed PSMs = 1 -> removed by min_psms=2
    return df


def original_algorithm(df, thresh, iterations, seed):
    """Literal re-statement of protein_complex_maps Features.extract_features (pearsonR, poisson_noise)."""
    np.random.seed(seed)
    d = df[df.sum(axis=1) >= thresh]
    d = d + (1 // len(d))
    mats = (np.nan_to_num(np.corrcoef(d + np.random.poisson(d))) for _ in range(iterations))
    m = sum(mats) / iterations
    sq = pd.DataFrame(m, columns=d.index.values, index=d.index).sort_index().sort_index(axis=1)
    off = sq.where(np.triu(np.ones(sq.shape), k=1).astype(bool))
    tidy = off.stack().reset_index()
    tidy.columns = ["ID1", "ID2", "pearsonR"]
    return tidy


def test_matches_original_algorithm_exactly_when_seeded():
    df = toy()
    ref = original_algorithm(df, 2, 25, seed=7)
    got = features.pearson_poisson(df, min_psms=2, iterations=25, seed=7, decimals=None).to_frame()
    assert list(got.ID1) == list(ref.ID1) and list(got.ID2) == list(ref.ID2)
    np.testing.assert_allclose(got.pearsonR.to_numpy(), ref.pearsonR.to_numpy().astype(np.float32), rtol=0, atol=1e-7)


def test_psm_filter_and_pair_count():
    df = toy()
    t = features.pearson_poisson(df, iterations=3, seed=1)
    kept = (df.sum(axis=1) >= 2).sum()
    assert "P5" not in t.proteins
    assert len(t) == kept * (kept - 1) // 2
    assert (t.i < t.j).all()
    assert list(t.proteins) == sorted(t.proteins)


def test_seed_reproducible_and_rounding():
    df = toy()
    a = features.pearson_poisson(df, iterations=5, seed=3)
    b = features.pearson_poisson(df, iterations=5, seed=3)
    c = features.pearson_poisson(df, iterations=5, seed=4)
    assert a.values.equals(b.values) and not a.values.equals(c.values)
    v = a.values.pearsonR.to_numpy().astype(np.float64)
    assert np.allclose(v, np.round(v, 4), atol=1e-6)


def test_constant_profile_gives_zero_not_nan():
    df = pd.DataFrame({"f1": [0, 0, 3.0], "f2": [0, 4.0, 3.0], "f3": [5.0, 0, 3.0]}, index=["A", "B", "C"])
    # no noise path: iterations=1 still adds Poisson noise; a row of zeros stays constant -> corr NaN -> 0
    df.loc["Z"] = [0.0, 0.0, 0.0]
    t = features.pearson_poisson(df, min_psms=0, iterations=1, seed=0)
    assert not np.isnan(t.values.pearsonR).any()


def test_merge_outer_join_missing_zero():
    t1 = features.PairTable(np.array(["A", "B", "C"]), np.array([0, 0], np.int32), np.array([1, 2], np.int32),
                            pd.DataFrame({"x": np.array([0.5, 0.25], np.float32)}))
    t2 = features.PairTable(np.array(["B", "C", "D"]), np.array([0, 1], np.int32), np.array([1, 2], np.int32),
                            pd.DataFrame({"y": np.array([0.75, 0.125], np.float32)}))
    m = features.merge_experiments({"pearsonR_e1": t1, "pearsonR_e2": t2}).to_frame()
    pairs = {(a, b): (x, y) for a, b, x, y in m[["ID1", "ID2", "pearsonR_e1", "pearsonR_e2"]].itertuples(index=False)}
    assert pairs == {("A", "B"): (0.5, 0.0), ("A", "C"): (0.25, 0.0), ("B", "C"): (0.0, 0.75), ("C", "D"): (0.0, 0.125)}


def test_merge_same_pair_both_experiments():
    t1 = features.PairTable(np.array(["A", "B"]), np.array([0], np.int32), np.array([1], np.int32), pd.DataFrame({"x": np.float32([0.1])}))
    t2 = features.PairTable(np.array(["A", "B"]), np.array([0], np.int32), np.array([1], np.int32), pd.DataFrame({"y": np.float32([0.2])}))
    m = features.merge_experiments({"a": t1, "b": t2}).to_frame()
    assert len(m) == 1 and m.a[0] == np.float32(0.1) and m.b[0] == np.float32(0.2)


def test_to_frame_space_ids():
    t = features.PairTable(np.array(["A", "B"]), np.array([0], np.int32), np.array([1], np.int32), pd.DataFrame({"x": np.float32([0.1])}))
    assert t.to_frame("space").ID[0] == "A B"


def test_load_elut_and_errors(tmp_path):
    p = tmp_path / "exp1.20230101.elut"
    p.write_text("protein\tGene_Name\tf1\tf2\tf3\nA\tgA\t1\t0\t2\nB\tgB\t0\t0\t1\n")
    df = elut.load_elut(p)
    assert list(df.columns) == ["f1", "f2", "f3"] and list(df.index) == ["A", "B"]
    assert elut.experiment_name(p) == "exp1"
    assert elut.summarize(df)["proteins_psms_ge_2"] == 1

    bad = tmp_path / "bad.elut"
    bad.write_text("protein\tf1\tf2\nA\t1\t2\nA\t3\t4\n")
    with pytest.raises(ValueError, match="duplicated"):
        elut.load_elut(bad)
    bad.write_text("protein\tnote\tf2\nA\tx\t2\nB\ty\t4\n")
    with pytest.raises(ValueError, match="non-numeric"):
        elut.load_elut(bad)


def test_load_workbook(tmp_path):
    p = tmp_path / "st11.xlsx"
    with pd.ExcelWriter(p) as w:
        pd.DataFrame({"UniProt_ACC": ["A", "B"], "Gene_Name": ["gA", "gB"], "f1": [1, 0], "f2": [2, 3]}).to_excel(w, sheet_name="SEC", index=False)
        pd.DataFrame({"UniProt_ACC": ["C"], "Gene_Name": ["gC"], "f1": [1], "f2": [1]}).to_excel(w, sheet_name="IEX", index=False)
    sheets, genes = elut.load_elution_workbook(p)
    assert set(sheets) == {"SEC", "IEX"} and list(sheets["SEC"].columns) == ["f1", "f2"]
    assert genes == {"A": "gA", "B": "gB", "C": "gC"}


def test_parquet_roundtrip(tmp_path):
    df = toy()
    t = features.merge_experiments({"pearsonR_a": features.pearson_poisson(df, iterations=3, seed=1),
                                    "pearsonR_b": features.pearson_poisson(df.iloc[1:], iterations=3, seed=2)})
    p = tmp_path / "f.parquet"
    features.write_parquet(t, p)
    r = features.read_parquet(p)
    assert list(r.proteins) == list(t.proteins) and (r.i == t.i).all() and (r.j == t.j).all()
    assert r.values.equals(t.values)


def test_load_published_matrix(tmp_path):
    import pyarrow as pa, pyarrow.parquet as pq
    df = pd.DataFrame({"ID": ["B A", "A C", "D B", "C D"], "pearsonR_x": [0.1, 0.2, 0.3, 0.4], "humap3_pearsonR_x": [0.01, 0.02, 0.03, 0.04]})
    p = tmp_path / "pub.parquet"
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), p, row_group_size=2)
    t = features.load_published_matrix(p)
    f = t.to_frame()
    assert list(t.proteins) == ["A", "B", "C", "D"] and (t.i < t.j).all()
    got = {(a, b): (round(float(x), 4), round(float(y), 4)) for a, b, x, y in f.itertuples(index=False)}
    assert got == {("A", "B"): (0.1, 0.01), ("A", "C"): (0.2, 0.02), ("B", "D"): (0.3, 0.03), ("C", "D"): (0.4, 0.04)}
    t2 = features.load_published_matrix(p, columns=["pearsonR_x"])
    assert list(t2.values.columns) == ["pearsonR_x"]
