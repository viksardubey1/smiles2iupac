"""Eval harness: score predictions against a split with bootstrap CIs."""

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd

from py2opsin import py2opsin
from grader import canon, tanimoto

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_split(split_path, pred_path=None):
    df = pd.read_csv(split_path)
    if pred_path:
        preds = pd.read_csv(pred_path)
        df = df.merge(preds[["CID", "prediction"]], on="CID", how="left")
        df["prediction"] = df["prediction"].fillna("")
    else:
        df["prediction"] = df["IUPACName"]
    return df


def compute_metrics(df):
    names = df["prediction"].tolist()
    smiles = df["SMILES"].tolist()
    true_names = df["IUPACName"].tolist()

    opsin_smiles = py2opsin(names)
    parse_ok = [bool(s) for s in opsin_smiles]
    matches = [bool(p) and canon(p) == canon(s) for p, s in zip(opsin_smiles, smiles)]
    exact = [p.strip().lower() == t.strip().lower() for p, t in zip(names, true_names)]
    tan = tanimoto(names, smiles)

    return {
        "structure_match": np.array(matches, dtype=float),
        "parse_rate": np.array(parse_ok, dtype=float),
        "exact_match": np.array(exact, dtype=float),
        "tanimoto": np.array(tan),
    }


def bootstrap_ci(values, n_resamples=1000, seed=0):
    rng = np.random.RandomState(seed)
    means = []
    for _ in range(n_resamples):
        sample = rng.choice(values, size=len(values), replace=True)
        means.append(sample.mean())
    lo, hi = np.percentile(means, [2.5, 97.5])
    return values.mean(), lo, hi


def print_metrics(label, metrics, n):
    print(f"\n--- {label} (n={n}) ---")
    for name in ("structure_match", "parse_rate", "exact_match", "tanimoto"):
        vals = metrics[name]
        mean, lo, hi = bootstrap_ci(vals)
        print(f"  {name:20s}: {mean:.4f}  [{lo:.4f}, {hi:.4f}]")


def print_bucketed(df, metrics, column, buckets, bucket_labels):
    for label, lo, hi in zip(bucket_labels, buckets[:-1], buckets[1:]):
        mask = (df[column] >= lo) & (df[column] < hi)
        n = mask.sum()
        if n == 0:
            continue
        sub = {k: v[mask.values] for k, v in metrics.items()}
        print_metrics(f"{column} {label}", sub, n)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default=str(DATA_DIR / "test.csv"))
    parser.add_argument("--preds", default=None)
    parser.add_argument("--hard", default=str(DATA_DIR / "hard.csv"))
    args = parser.parse_args()

    df = load_split(args.split, args.preds)
    metrics = compute_metrics(df)

    print_metrics("Overall", metrics, len(df))

    # By heavy atom count
    ha_buckets = [0, 16, 26, 41]
    ha_labels = ["1-15", "16-25", "26-40"]
    print_bucketed(df, metrics, "HeavyAtomCount", ha_buckets, ha_labels)

    # By ring count
    from rdkit import Chem
    def _ring_count(s):
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            return 0
        try:
            return mol.GetRingInfo().NumRings()
        except RuntimeError:
            return 0
    df["_rings"] = df["SMILES"].apply(_ring_count)
    ring_buckets = [0, 1, 2, 3, 100]
    ring_labels = ["0", "1", "2", "3+"]
    print_bucketed(df, metrics, "_rings", ring_buckets, ring_labels)

    # Hard set
    hard_df = load_split(args.hard, args.preds)
    hard_metrics = compute_metrics(hard_df)
    print_metrics("Hard set", hard_metrics, len(hard_df))

    # 20 random examples
    rng = random.Random(0)
    sample_idx = rng.sample(range(len(df)), min(20, len(df)))
    print("\n--- 20 Random Examples ---")
    print(f"{'SMILES':50s} {'True Name':40s} {'Predicted':40s} {'Match'}")
    for i in sample_idx:
        row = df.iloc[i]
        m = bool(metrics["structure_match"][i])
        print(f"{row['SMILES']:50s} {row['IUPACName']:40s} {row['prediction']:40s} {m}")


if __name__ == "__main__":
    main()
