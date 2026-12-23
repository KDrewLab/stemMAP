import json
import warnings

import numpy as np
import pandas as pd
import pytest

from stemmap import config, selection

P, R = selection.P, selection.R


@pytest.fixture
def table(tmp_path):
    #            ii  thr   frac   dens  ovl  infl   P     R
    rows = [(0, 0.99, 0.01, 0.35, 0.7, 7.0, 0.95, 0.10),   # very precise (front)
            (1, 0.99, 0.01, 0.35, 0.8, 1.2, 0.70, 0.22),   # best F0.5 (front)
            (2, 0.95, 0.05, 0.35, 0.8, 1.2, 0.50, 0.20),   # dominated by 1
            (3, 0.80, 0.20, 0.35, 0.8, 1.2, 0.40, 0.34),   # best F2 (front)
            (4, 0.80, 0.20, 0.35, 0.8, 3.0, 0.33, 0.33),   # dominated by 3
            (5, 0.50, 0.60, 0.35, 0.8, 1.2, 0.20, 0.36)]   # most recall (front)
    df = pd.DataFrame(rows, columns=["ii", "threshold", "fraction_requested", "density", "overlap", "inflation", P, R])
    df["clusters"] = [100, 200, 300, 400, 500, 600]
    df["proteins"] = df["clusters"] * 3
    df["fraction_kept"] = df["fraction_requested"]
    files = []
    for ii in df["ii"]:
        f = tmp_path / f"clusters.ii{ii}.nr.txt"
        f.write_text(f"A{ii} B{ii}\nC{ii} D{ii} E{ii}\n")
        files.append(str(f))
    df["nr_file"] = files
    return df


def test_pareto_front(table):
    assert selection.pareto_front(table).tolist() == [True, True, False, True, False, True]


def test_fbeta_suggestions(table):
    s = selection.fbeta_suggestions(table, 0.5, 2.0, top=3)
    assert s["precision"]["best_ii"] == 1 and s["recall"]["best_ii"] == 3
    assert s["precision"]["column"] == "F0.5" and len(s["precision"]["top"]) == 3
    assert s["recall"]["top"]["close_to_best"].iloc[0]


def test_close_to_best_flags_ties(table):
    t = table.copy()
    t.loc[t.ii == 5, R] = 0.345; t.loc[t.ii == 5, P] = 0.39       # F2 within 0.01 of run 3
    top = selection.fbeta_suggestions(t, 0.5, 2.0, top=3)["recall"]["top"]
    assert top["close_to_best"].sum() >= 2


def test_auto_picks_ordered_by_precision(table):
    picks = selection.resolve_picks(table, "auto")
    assert picks["ii"].tolist() == [1, 3]
    assert picks["confidence"].tolist() == [1, 2]
    assert picks["chosen_by"].tolist() == ["best F0.5", "best F2"]


def test_auto_same_run_for_both_betas(table):
    t = table[table.ii.isin([0, 2, 4])].copy()
    t.loc[t.ii == 2, [P, R]] = [0.9, 0.5]                           # dominates everything
    with pytest.warns(UserWarning, match="only one"):
        picks = selection.resolve_picks(t, "auto")
    assert picks["ii"].tolist() == [2]


def test_more_than_two_picks_by_number_and_settings(table):
    picks = selection.resolve_picks(table, [5, {"fraction": 0.01, "density": 0.35, "overlap": 0.7, "inflation": 7}, 3])
    assert picks["ii"].tolist() == [0, 3, 5]                         # precision order
    assert picks["confidence"].tolist() == [1, 2, 3]
    assert picks["chosen_by"].tolist() == ["picked by settings", "picked by run number", "picked by run number"]
    by_thr = selection.resolve_picks(table, [{"threshold": 0.8, "density": 0.35, "overlap": 0.8, "inflation": 3}, 0])
    assert by_thr["ii"].tolist() == [0, 4]


@pytest.mark.parametrize("bad, msg", [
    ([9], "not in the sweep"),
    ([{"fraction": 0.2, "density": 0.35, "overlap": 0.8}], "needs"),
    ([{"fraction": 0.2, "threshold": 0.8, "density": 0.35, "overlap": 0.8, "inflation": 1.2}], "needs"),
    ([{"fraction": 0.3, "density": 0.35, "overlap": 0.8, "inflation": 1.2}], "matches 0 runs"),
    ([1, 1], "more than once"),
    ([], "empty"),
    ("best", "must be 'auto'"),
    (["3"], "run number or a dict"),
])
def test_bad_picks(table, bad, msg):
    with pytest.raises(ValueError, match=msg):
        selection.resolve_picks(table, bad)


def test_warns_when_order_is_odd(table):
    t = table.copy()
    t.loc[t.ii == 0, R] = 0.5                                        # most precise run also has most recall
    with pytest.warns(UserWarning, match="higher recall"):
        selection.resolve_picks(t, [0, 3])


def test_plots_and_write_selection(table, tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        picks = selection.resolve_picks(table, [0, 3, 5])
    fig = selection.pr_plot(table, picks, reference={"2024 ii52": (0.93, 0.14)})
    names = [tr.name for tr in fig.data]
    assert names == ["runs", "Pareto front", "F-beta suggestions", "picked", "2024 ii52"]
    assert "inflation" in fig.data[0].hovertemplate
    png = selection.pr_plot_static(table, picks, tmp_path / "pr.png", reference={"2024 ii52": (0.93, 0.14)})
    assert png.stat().st_size > 1000
    info = selection.write_selection(table, picks, tmp_path / "selection", cluster_picks=[0, 3, 5])
    sel = tmp_path / "selection"
    assert sorted(p.name for p in sel.iterdir()) == ["pick1_ii0.txt", "pick2_ii3.txt", "pick3_ii5.txt", "picks.json",
                                                      "sweep_table_scored.csv"]
    assert (sel / "pick2_ii3.txt").read_text() == "A3 B3\nC3 D3 E3\n"
    assert json.loads((sel / "picks.json").read_text())["picks"][0]["ii"] == 0 == info["picks"][0]["ii"]


def test_config_cluster_picks():
    assert config.make_config("custom")["cluster_picks"] == "auto"
    rep = config.make_config("reproduce_stemMAP")["cluster_picks"]
    fr = config.PUBLISHED_THRESHOLD_FRACTIONS
    assert [(p["fraction"], p["overlap"], p["inflation"]) for p in rep] == [(fr[0.987], 0.7, 7), (fr[0.8], 0.8, 1.2)]
    for bad in ([], "best", [True], [-1], [0.5]):
        with pytest.raises(ValueError, match="cluster_picks"):
            config.validate(config.make_config("custom", cluster_picks=bad))


def test_reproduce_picks_are_in_the_reproduce_plan():
    from stemmap import sweep
    cfg = config.make_config("reproduce_stemMAP")
    scores = np.sort(np.random.default_rng(0).uniform(0.1, 1, 200_000))[::-1]
    plan = sweep.plan(scores, cfg)
    plan[P], plan[R] = np.linspace(0.9, 0.1, len(plan)), np.linspace(0.1, 0.4, len(plan))
    picks = selection.resolve_picks(plan, cfg["cluster_picks"])
    assert len(picks) == 2
    assert sorted(picks[["overlap", "inflation"]].values.tolist()) == [[0.7, 7.0], [0.8, 1.2]]


def test_parse_picks():
    d = [{"fraction": 0.1, "density": 0.35, "overlap": 0.8, "inflation": 1.2}]
    assert selection.parse_picks("", d) is d and selection.parse_picks(None, "auto") == "auto"
    assert selection.parse_picks(" Auto ", d) == "auto"
    assert selection.parse_picks("36, 4,18", d) == [36, 4, 18]
    with pytest.raises(ValueError, match="run numbers"):
        selection.parse_picks("36, ii4", d)
