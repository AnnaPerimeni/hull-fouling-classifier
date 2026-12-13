"""Split a manifest so one vessel never appears in two splits.
Input CSV columns: file, vessel_id, dup_group
Usage: python split_by_group.py manifest.csv splits.csv
"""
import sys

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def merge_groups(df):
    """Link vessels that share near-duplicate images."""
    parent = {v: v for v in df.vessel_id.unique()}

    def root(v):
        while parent[v] != v:
            v = parent[v]
        return v

    for _, g in df.groupby("dup_group"):
        vs = list(g.vessel_id.unique())
        for v in vs[1:]:
            parent[root(v)] = root(vs[0])
    return df.vessel_id.map(root)


def main(src, dst):
    df = pd.read_csv(src, dtype={"vessel_id": str})
    if df[["file", "vessel_id", "dup_group"]].isna().any().any():
        sys.exit("Manifest has empty file, vessel_id or dup_group values")
    g = merge_groups(df)
    if g.nunique() < 3:
        sys.exit("Need at least 3 independent vessel groups")
    first = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    rest, test = next(first.split(df, groups=g))
    second = GroupShuffleSplit(n_splits=1, test_size=0.1765, random_state=42)
    tr, va = next(second.split(df.iloc[rest], groups=g.iloc[rest]))
    df["split"] = "test"
    df.loc[df.index[rest[tr]], "split"] = "train"
    df.loc[df.index[rest[va]], "split"] = "val"
    assert df.groupby(g).split.nunique().max() == 1, "leakage"
    df.to_csv(dst, index=False)
    print(df.split.value_counts().to_string())


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
