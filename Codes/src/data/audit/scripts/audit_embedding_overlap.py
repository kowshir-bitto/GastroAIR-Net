"""
Embedding-level overlap between two collections (complements audit_overlap.py).

For every image of A, the nearest image of B by DINOv2 cosine distance. The
near-duplicate threshold is the one that defines GastroPath's pseudo-groups
(d* = 0.15); 0.05 is reported as a near-identical tier. Within-collection mode
(--b omitted) excludes self-matches.

    python audit_embedding_overlap.py --a Data/audit/gastropath --b Data/audit/gastroendonet --out Outputs/audit/gp_vs_gen
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

THRESH = (0.02, 0.05, 0.10, 0.15)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, type=Path)
    ap.add_argument("--b", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--chunk", type=int, default=2048)
    args = ap.parse_args()
    ea, ma = np.load(args.a.with_suffix(".npy")), pd.read_csv(args.a.with_suffix(".csv"))
    same = args.b is None
    eb, mb = (ea, ma) if same else (np.load(args.b.with_suffix(".npy")), pd.read_csv(args.b.with_suffix(".csv")))
    nn_d = np.empty(len(ea), dtype=np.float32)
    nn_j = np.empty(len(ea), dtype=np.int64)
    for s in range(0, len(ea), args.chunk):
        sim = ea[s:s + args.chunk] @ eb.T
        if same:
            for r in range(sim.shape[0]):
                sim[r, s + r] = -2.0
        j = sim.argmax(axis=1)
        nn_j[s:s + args.chunk] = j
        nn_d[s:s + args.chunk] = 1.0 - sim[np.arange(len(j)), j]
    df = pd.DataFrame({"relpath": ma["relpath"], "cls": ma["cls"], "nn_relpath": mb["relpath"].to_numpy()[nn_j],
                       "nn_cls": mb["cls"].to_numpy()[nn_j], "nn_cos_dist": nn_d})
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / "nearest.csv", index=False)
    summ = {"n_a": len(ea), "n_b": len(eb), "mode": "within" if same else "between",
            "overall": {f"le_{t}": int((nn_d <= t).sum()) for t in THRESH},
            "per_class": {c: {"n": int((df.cls == c).sum()),
                              **{f"le_{t}": int(((df.cls == c) & (df.nn_cos_dist <= t)).sum()) for t in THRESH}}
                          for c in sorted(df.cls.unique())},
            "median_nn_dist": float(np.median(nn_d))}
    (args.out / "summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
