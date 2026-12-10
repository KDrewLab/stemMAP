import importlib.util
import os
import shutil

import numpy as np
import pytest

from stemmap import config, sweep


def _write_network(path, rows):
    with open(path, "w") as fh:
        for a, b, s in rows:
            fh.write(f"{a}\t{b}\t{s!r}\n")


def test_threshold_for_fraction_and_counts():
    s = np.array([0.99, 0.99, 0.9, 0.8, 0.8, 0.8, 0.5, 0.3, 0.2, 0.1])
    assert sweep.threshold_for_fraction(s, 0.1) == 0.99          # rank 1
    assert sweep.threshold_for_fraction(s, 0.4) == 0.8           # rank 4; ties keep 6 pairs
    assert sweep.n_pairs_at_or_above(s, 0.8) == 6
    assert sweep.threshold_for_fraction(s, 1.0) == 0.1
    assert sweep.threshold_for_fraction(s, 1e-9) == 0.99         # at least one pair
    with pytest.raises(ValueError):
        sweep.threshold_for_fraction(s, 0)


def test_read_network_scores_checks_order(tmp_path):
    p = tmp_path / "n.pairsWprob"
    _write_network(p, [("A", "B", 0.9), ("A", "C", 0.5)])
    assert list(sweep.read_network_scores(p)) == [0.9, 0.5]
    _write_network(p, [("A", "B", 0.5), ("A", "C", 0.9)])
    with pytest.raises(ValueError):
        sweep.read_network_scores(p)


def test_plan_fractions_thresholds_and_extras():
    s = np.linspace(1.0, 0.1, 1000)
    cfg = config.make_config(sweep_fractions=[0.01, 0.5, 1.0], mcl_inflations=[1.2, 3],
                             clustering_combinations=[{"fraction": 0.01, "density": 0.35, "overlap": 0.7, "inflation": 7},
                                                      (0.5, 0.35, 0.8, 3)])
    p = sweep.plan(s, cfg)
    assert len(p) == 3 * 2 + 2 and list(p["ii"]) == list(range(8))
    assert p.loc[0, "n_pairs"] == 10 and p.loc[0, "fraction_requested"] == 0.01
    assert set(p[p.source == "extra"]["overlap"]) == {0.7, 0.8}
    assert p["fraction_kept"].max() == 1.0
    t = sweep.threshold_table(p, len(s))
    assert list(t["runs"]) == [3, 2, 1, 2]       # 0.01 (+ extra at overlap 0.7), 0.5 fraction, score 0.5, 1.0
    # explicit score thresholds replace fractions; duplicates collapse
    cfg2 = config.make_config(sweep_thresholds=[0.9, 0.5], mcl_inflations=[2], clustering_combinations=[(0.9, 0.35, 0.8, 2)])
    p2 = sweep.plan(s, cfg2)
    assert len(p2) == 2 and p2["fraction_requested"].isna().all()


def test_reproduce_preset_plan_size():
    s = np.linspace(1.0, 0.1, 100000)
    p = sweep.plan(s, config.make_config(preset="reproduce_stemMAP"))
    assert len(p) == 12 * 3 + 1          # 12 fractions x inflations 1.2 / 3 / 7 + ii52's setting


def test_write_threshold_network(tmp_path):
    src, dst = tmp_path / "n.pairsWprob", tmp_path / "f.pairsWprob"
    _write_network(src, [("A", "B", 0.95), ("A", "C", 0.9), ("B", "C", 0.9), ("C", "D", 0.4)])
    assert sweep.write_threshold_network(src, 0.9, dst) == 3
    assert dst.read_text().count("\n") == 3 and not (tmp_path / "f.pairsWprob.partial").exists()


def test_f_beta_and_same_clusters(tmp_path):
    assert np.isclose(sweep.f_beta(0.5, 0.5, 2.0), 0.5)
    assert sweep.f_beta(0.0, 0.0, 0.5) == 0.0
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    a.write_text("A B C\nD E\n")
    b.write_text("E D\nC A B\n")
    assert sweep.same_clusters(a, b)


TOOLS = (importlib.util.find_spec("protein_complex_maps") is not None and shutil.which("java") and
         os.path.exists(os.environ.get("MCL_BIN", "/usr/bin/mcl")) and os.path.exists(os.environ.get("CLUSTERONE_JAR", "")))


@pytest.mark.slow
@pytest.mark.skipif(not TOOLS, reason="needs protein_complex_maps, java, MCL_BIN and CLUSTERONE_JAR")
def test_small_sweep_end_to_end(tmp_path):
    # two dense groups joined by one weak edge
    rows = []
    for g in (["A", "B", "C", "D"], ["E", "F", "G", "H"]):
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                rows.append((g[i], g[j], 0.95 - 0.01 * (i + j)))
    rows.append(("D", "E", 0.2))
    rows.sort(key=lambda r: -r[2])
    net = tmp_path / "net.pairsWprob"
    _write_network(net, rows)
    gs = tmp_path / "gs.txt"
    gs.write_text("A B C D\nE F G H\n")
    s = sweep.read_network_scores(net)
    cfg = config.make_config(sweep_fractions=[0.5, 1.0], mcl_inflations=[2])
    p = sweep.plan(s, cfg)
    kw = dict(clusterone_jar=os.environ["CLUSTERONE_JAR"], mcl_bin=os.environ.get("MCL_BIN", "/usr/bin/mcl"), samples=200)
    res = sweep.run_sweep(net, p, tmp_path / "sweep", gs, **kw, progress=False)
    assert (res["clusters"] >= 1).all() and res["weighted_clique_precision"].notna().all()
    again = sweep.run_sweep(net, p, tmp_path / "sweep", gs, **kw, progress=False)      # resumes from result.json
    assert again["weighted_clique_recall"].tolist() == res["weighted_clique_recall"].tolist()
    m1 = sweep.clique_metric(res.loc[0, "nr_file"], gs, seed=7, samples=200)
    m2 = sweep.clique_metric(res.loc[0, "nr_file"], gs, seed=7, samples=200)
    assert m1 == m2                                                                     # seeded -> identical
