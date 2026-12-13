"""Audit an image dataset: count, size, brightness, sharpness, duplicates.
Usage: python audit_dataset.py IMAGE_DIR OUT_DIR
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def dhash(gray):
    """64-bit difference hash: similar pictures give similar bits."""
    a = np.asarray(gray.resize((9, 8)), dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).ravel()


def inspect(path):
    with Image.open(path) as im:
        w, h = im.size
        gray = im.convert("L")
    small = gray.copy()
    small.thumbnail((512, 512))
    a = np.asarray(small, dtype=np.float32)
    lap = (a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:]
           - 4 * a[1:-1, 1:-1])
    row = {"file": str(path), "width": w, "height": h,
           "brightness": float(a.mean()), "contrast": float(a.std()),
           "sharpness": float(lap.var())}
    return row, dhash(gray)


def main(src, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in Path(src).rglob("*") if p.suffix.lower() in EXTS)
    if not files:
        sys.exit(f"No images found under {src}")
    rows, hashes, bad = [], [], []
    for p in files:
        try:
            row, h = inspect(p)
            rows.append(row)
            hashes.append(h)
        except Exception as e:  # corrupt or unsupported file
            bad.append(f"{p}: {e}")
    if not rows:
        sys.exit("No readable images")
    df = pd.DataFrame(rows)
    H = np.array(hashes)
    group = list(range(len(H)))

    def root(i):
        while group[i] != i:
            group[i] = group[group[i]]
            i = group[i]
        return i

    for i in range(len(H) - 1):
        near = np.nonzero((H[i + 1:] != H[i]).sum(axis=1) <= 4)[0]
        for j in near + i + 1:
            group[root(int(j))] = root(i)
    df["dup_group"] = [root(i) for i in range(len(H))]
    df.to_csv(out / "audit.csv", index=False)
    (out / "unreadable.txt").write_text("\n".join(bad))
    sizes = df.groupby("dup_group").size()
    print(f"readable images        : {len(df)}")
    print(f"unreadable files       : {len(bad)}")
    print(f"median size            : {df.width.median():.0f} x {df.height.median():.0f}")
    print(f"near-duplicate groups  : {(sizes > 1).sum()}")
    print(f"distinct after grouping: {len(sizes)}")
    print(f"dark (brightness < 40) : {(df.brightness < 40).sum()}")
    print(f"flat (contrast < 15)   : {(df.contrast < 15).sum()}")
    cols = ["file", "sharpness"]
    print("least sharp 5:")
    print(df.nsmallest(5, "sharpness")[cols].to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
