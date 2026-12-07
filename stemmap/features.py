"""Pairwise co-elution features.

``pearson_poisson`` reproduces protein_complex_maps ``extract_features.py -f pearsonR -r poisson_noise -i 100 -t 2``:
keep proteins with summed PSMs >= ``min_psms``; average, over ``iterations`` copies of ``X + Poisson(X)``,
``nan_to_num(corrcoef(.))``; keep the upper triangle with proteins sorted by ID. It uses numpy's legacy
``RandomState(seed)`` with the same call order as the original, so with the same seed the values are identical
to the original script seeded the same way (``np.random.seed(seed)``).

Pairs are stored compactly (int32 protein codes + float32 values) so stem.MAP-sized data fit in free Colab.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class PairTable:
    """Pairs ``(proteins[i], proteins[j])`` with ``i < j`` (``proteins`` sorted) and one or more value columns."""

    proteins: np.ndarray            # sorted protein IDs (str)
    i: np.ndarray                   # int32 codes into proteins
    j: np.ndarray                   # int32 codes into proteins, i < j
    values: pd.DataFrame            # one float32 column per feature, same length as i

    def __len__(self):
        return len(self.i)

    def key(self) -> np.ndarray:
        """int64 pair key ``i * n + j`` (unique per unordered pair for this protein list)."""
        n = np.int64(len(self.proteins))
        return self.i.astype(np.int64) * n + self.j.astype(np.int64)

    def to_frame(self, id_style: str = "columns") -> pd.DataFrame:
        """Expand to a pandas frame: ``ID1, ID2, <values>`` or (``id_style='space'``) ``ID = 'ID1 ID2'``."""
        a = self.proteins[self.i]
        b = self.proteins[self.j]
        if id_style == "columns":
            out = pd.DataFrame({"ID1": a, "ID2": b})
        elif id_style == "space":
            out = pd.DataFrame({"ID": np.char.add(np.char.add(a.astype(str), " "), b.astype(str))})
        else:
            raise ValueError("id_style must be 'columns' or 'space'")
        return pd.concat([out, self.values.reset_index(drop=True)], axis=1)

    def memory_mb(self) -> float:
        return (self.i.nbytes + self.j.nbytes + self.values.memory_usage(index=False).sum()) / 2**20


def psm_filter(df: pd.DataFrame, min_psms: int = 2) -> pd.DataFrame:
    """Keep proteins whose summed PSMs over all fractions are >= ``min_psms`` (original: ``sum >= thresh``)."""
    return df[df.sum(axis=1) >= min_psms]


def pearson_poisson(df: pd.DataFrame, min_psms: int = 2, iterations: int = 100, seed: int | None = 42,
                    decimals: int | None = 4, column: str = "pearsonR", progress: bool = False) -> PairTable:
    """Poisson-noise-resampled Pearson correlation for every pair of proteins in one experiment.

    ``decimals=None`` keeps full precision (as the original ``.feat`` files); 4 rounds as the merged matrix.
    """
    if iterations < 1:
        raise ValueError("iterations must be >= 1")
    x = psm_filter(df, min_psms)
    if len(x) < 2:
        raise ValueError(f"fewer than 2 proteins with >= {min_psms} PSMs")
    rng = np.random.RandomState(seed)               # legacy stream: same draws as np.random.seed(seed)
    X = x.to_numpy(dtype=np.float64)                # rows in file order, as the original
    total = None
    for it in range(iterations):
        noisy = X + rng.poisson(X)
        with np.errstate(invalid="ignore", divide="ignore"):   # constant profiles -> NaN -> 0, as the original
            r = np.nan_to_num(np.corrcoef(noisy))
        if total is None:
            total = r
        else:
            np.add(total, r, out=total)            # in place; same arithmetic as sum(generator)
        del noisy, r
        if progress and (it + 1) % 10 == 0:
            print(f"  iteration {it + 1}/{iterations}")
    np.divide(total, iterations, out=total)
    mean = total

    # sort proteins by ID (original sorts the square frame's index and columns); upper triangle, row by row
    order = np.argsort(x.index.to_numpy().astype(str), kind="stable")
    proteins = x.index.to_numpy().astype(str)[order]
    n = len(proteins)
    m = n * (n - 1) // 2
    ii = np.empty(m, dtype=np.int32)
    jj = np.empty(m, dtype=np.int32)
    vals = np.empty(m, dtype=np.float32)
    pos = 0
    for a in range(n - 1):
        k = n - 1 - a
        row = mean[order[a], order[a + 1:]]
        if decimals is not None:
            row = np.round(row, decimals)
        vals[pos:pos + k] = row
        ii[pos:pos + k] = a
        jj[pos:pos + k] = np.arange(a + 1, n, dtype=np.int32)
        pos += k
    del mean, total
    return PairTable(proteins=proteins, i=ii, j=jj, values=pd.DataFrame({column: vals}))


def merge_experiments(tables: dict) -> PairTable:
    """Outer-join per-experiment PairTables on the unordered pair; missing values = 0.

    ``tables``: ``{column name: PairTable}`` (each with a single value column). Column order = dict order.
    """
    names = list(tables)
    proteins = np.unique(np.concatenate([t.proteins for t in tables.values()]))
    n = np.int64(len(proteins))
    keys = []
    for t in tables.values():
        g = np.searchsorted(proteins, t.proteins).astype(np.int64)   # local code -> global code (order kept)
        keys.append(g[t.i] * n + g[t.j])
    all_keys = np.unique(np.concatenate(keys))
    cols = {}
    for name, t, k in zip(names, tables.values(), keys):
        col = np.zeros(len(all_keys), dtype=np.float32)
        col[np.searchsorted(all_keys, k)] = t.values.iloc[:, 0].to_numpy(dtype=np.float32)
        cols[name] = col
    del keys
    return PairTable(proteins=proteins, i=(all_keys // n).astype(np.int32), j=(all_keys % n).astype(np.int32),
                     values=pd.DataFrame(cols))


def load_published_matrix(path, columns=None, progress: bool = False) -> PairTable:
    """Read the published stem.MAP parquet (``ID`` = 'P1 P2' + feature columns) one row group at a time.

    IDs are mapped to int32 codes row group by row group (a small protein dictionary), so only compact
    arrays accumulate: ~32 MB per 1M rows (2 x int32 + 6 x float32). Pair order normalised so i < j.
    """
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(str(path))
    all_cols = [c for c in pf.schema_arrow.names if c != "ID"]
    columns = all_cols if columns is None else list(columns)
    n_rows = pf.metadata.num_rows
    ca = np.empty(n_rows, dtype=np.int32)
    cb = np.empty(n_rows, dtype=np.int32)
    vals = {c: np.empty(n_rows, dtype=np.float32) for c in columns}
    code_of: dict = {}
    pos = 0
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg, columns=["ID"] + columns)
        parts = pc.split_pattern(tbl.column("ID"), " ", max_splits=1)
        first = pc.list_element(parts, 0).to_numpy(zero_copy_only=False)
        second = pc.list_element(parts, 1).to_numpy(zero_copy_only=False)
        k = len(first)
        local, uniq = pd.factorize(np.concatenate([first, second]))
        lut = np.fromiter((code_of.setdefault(u, len(code_of)) for u in uniq), dtype=np.int32, count=len(uniq))
        ca[pos:pos + k] = lut[local[:k]]
        cb[pos:pos + k] = lut[local[k:]]
        for c in columns:
            vals[c][pos:pos + k] = tbl.column(c).to_numpy().astype(np.float32)
        pos += k
        del tbl, parts, first, second, local
        if progress and (rg + 1) % 10 == 0:
            print(f"  row group {rg + 1}/{pf.num_row_groups}")
    # recode so proteins are sorted (codes then follow ID order, as everywhere else)
    names = np.array(list(code_of), dtype=str)
    order = np.argsort(names, kind="stable")
    remap = np.empty(len(names), dtype=np.int32)
    remap[order] = np.arange(len(names), dtype=np.int32)
    ca = remap[ca]; cb = remap[cb]
    i = np.minimum(ca, cb); j = np.maximum(ca, cb)
    del ca, cb
    return PairTable(proteins=names[order], i=i, j=j, values=pd.DataFrame(vals))


def write_parquet(table: PairTable, path, chunk_rows: int = 5_000_000) -> None:
    """Write a PairTable as parquet: ``ID1, ID2`` (dictionary-encoded protein IDs) + value columns.

    IDs are written from the int32 codes in chunks, never expanded to Python strings, so memory stays
    close to the table itself. Any parquet reader sees ID1/ID2 as ordinary string columns.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    dictionary = pa.array(table.proteins.astype(str))
    writer = None
    try:
        for start in range(0, max(len(table), 1), chunk_rows):
            stop = min(start + chunk_rows, len(table))
            arrays = [pa.DictionaryArray.from_arrays(pa.array(table.i[start:stop]), dictionary),
                      pa.DictionaryArray.from_arrays(pa.array(table.j[start:stop]), dictionary)]
            names = ["ID1", "ID2"]
            for c in table.values.columns:
                arrays.append(pa.array(table.values[c].to_numpy()[start:stop]))
                names.append(c)
            batch = pa.Table.from_arrays(arrays, names=names)
            if writer is None:
                writer = pq.ParquetWriter(str(path), batch.schema)
            writer.write_table(batch)
    finally:
        if writer is not None:
            writer.close()


def read_parquet(path) -> PairTable:
    """Read a parquet written by ``write_parquet`` (or any ``ID1, ID2, <values>`` parquet) into a PairTable."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(str(path))
    value_cols = [c for c in pf.schema_arrow.names if c not in ("ID1", "ID2")]
    n_rows = pf.metadata.num_rows
    ca = np.empty(n_rows, dtype=np.int32); cb = np.empty(n_rows, dtype=np.int32)
    vals = {c: np.empty(n_rows, dtype=np.float32) for c in value_cols}
    code_of: dict = {}
    pos = 0
    for rg in range(pf.num_row_groups):
        tbl = pf.read_row_group(rg)
        k = tbl.num_rows
        for col, out in (("ID1", ca), ("ID2", cb)):
            arr = tbl.column(col).combine_chunks()
            if not pa.types.is_dictionary(arr.type):
                arr = arr.dictionary_encode()
            dic = arr.dictionary.to_numpy(zero_copy_only=False)
            lut = np.fromiter((code_of.setdefault(u, len(code_of)) for u in dic), dtype=np.int32, count=len(dic))
            out[pos:pos + k] = lut[arr.indices.to_numpy(zero_copy_only=False)]
        for c in value_cols:
            vals[c][pos:pos + k] = tbl.column(c).to_numpy().astype(np.float32)
        pos += k
    names = np.array(list(code_of), dtype=str)
    order = np.argsort(names, kind="stable")
    remap = np.empty(len(names), dtype=np.int32); remap[order] = np.arange(len(names), dtype=np.int32)
    ca = remap[ca]; cb = remap[cb]
    return PairTable(proteins=names[order], i=np.minimum(ca, cb), j=np.maximum(ca, cb), values=pd.DataFrame(vals))
