import pandas as pd
import pytest

from stemmap import orthologs as o

ROWS = [  # Group-id, Bitscore, Species, Inparalog-score, Protein-name, Seed-score
    (1, 100, "10090.fa", 1.0, "m1", 1.0), (1, 100, "9606.fa", 1.0, "h1", 1.0),       # one-to-one
    (2, 90, "10090.fa", 1.0, "m2", 1.0), (2, 90, "9606.fa", 1.0, "h2", 0.9),         # one-to-one, seed < 1
    (3, 80, "10090.fa", 1.0, "m3", 1.0), (3, 80, "10090.fa", 1.0, "m3b", 1.0), (3, 80, "9606.fa", 1.0, "h3", 1.0),  # 2 mouse
    (4, 70, "10090.fa", 1.0, "m4", 1.0), (4, 70, "9606.fa", 1.0, "h4", 1.0), (4, 70, "10090.fa", 0.4, "m4b", 0.5),  # inparalog < 1 dropped -> one-to-one
    (5, 60, "9606.fa", 1.0, "h5", 1.0),                                              # human only
]


def table():
    return pd.DataFrame(ROWS, columns=o.SQLTABLE_COLUMNS)


def test_one_to_one_rule():
    m = o.one_to_one_mapping(table(), 10090, target_label="Mouse")
    assert list(m.columns) == ["Group-id", "Human_id", "Mouse_id"]
    assert list(m.itertuples(index=False, name=None)) == [(1, "h1", "m1"), (2, "h2", "m2"), (4, "h4", "m4")]
    s = o.one_to_one_mapping(table(), 10090, seed_score_filter=True)
    assert list(s["Group-id"]) == [1, 4]


def test_read_sqltable_both_formats(tmp_path):
    raw = tmp_path / "raw.txt"
    table().to_csv(raw, sep="\t", header=False, index=False)
    csv = tmp_path / "hdr.csv"
    table().to_csv(csv, index=False)
    a, b = o.read_sqltable(raw), o.read_sqltable(csv)
    assert a.equals(b)


def test_map_pairs_and_complexes():
    d = {"h1": "m1", "h2": "m2", "h4": "m4"}
    pairs = pd.DataFrame({"id1": ["h1", "h1", "h5"], "id2": ["h2", "h3", "h4"]})
    mp, c = o.map_pairs(pairs, d)
    assert list(mp.itertuples(index=False, name=None)) == [("m1", "m2")]
    assert c == {"input": 3, "mapped": 1, "dropped_unmapped": 2}
    cx = [["h1", "h2"], ["h1", "h2", "h3"], ["h4", "h5"]]
    assert o.map_complexes(cx, d) == [["m1", "m2"]]
    assert o.map_complexes(cx, d, rule="drop_unmapped") == [["m1", "m2"], ["m1", "m2"]]
    assert o.complex_pairs([["a", "b", "c"]]) == {frozenset("ab"), frozenset("ac"), frozenset("bc")}


def test_as_dict_one_to_one_check():
    with pytest.raises(ValueError):
        o.as_dict(pd.DataFrame({"Group-id": [1, 2], "Human_id": ["h1", "h1"], "Mouse_id": ["m1", "m2"]}))
    assert o.identity_mapping(["A"]) == {"A": "A"}
