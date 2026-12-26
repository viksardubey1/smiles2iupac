"""Clean PubChem data and split by Murcko scaffold."""

import glob
import random
from collections import defaultdict
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
OUT_DIR = Path(__file__).resolve().parent.parent / "data"


def load_raw() -> pd.DataFrame:
    files = sorted(glob.glob(str(RAW_DIR / "batch_*.csv")))
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["IUPACName"])
    df = df[df["IUPACName"] != ""]
    df = df[~df["SMILES"].str.contains(".", regex=False)]
    df = df[df["HeavyAtomCount"] <= 40]
    df = df[df["SMILES"].apply(lambda s: Chem.MolFromSmiles(s) is not None)]
    df["_canon"] = df["SMILES"].apply(lambda s: Chem.MolToSmiles(Chem.MolFromSmiles(s)))
    df = df.drop_duplicates(subset="_canon")
    df = df.drop(columns="_canon").reset_index(drop=True)
    return df


def _get_scaffold(smi: str) -> str:
    mol = Chem.MolFromSmiles(smi)
    return MurckoScaffoldSmiles(mol=mol, includeChirality=False)


def scaffold_split(
    df: pd.DataFrame, seed: int = 0, train_frac: float = 0.8, val_frac: float = 0.1
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    scaffolds = df["SMILES"].apply(_get_scaffold)

    # Group row indices by scaffold; ring-free molecules get unique keys.
    groups: dict[str, list[int]] = defaultdict(list)
    ring_free_counter = 0
    for idx, scaff in scaffolds.items():
        if scaff == "":
            groups[f"__ringfree_{ring_free_counter}__"] = [idx]
            ring_free_counter += 1
        else:
            groups[scaff].append(idx)

    total = len(df)
    train_target = train_frac * total
    val_target = val_frac * total

    # Large scaffold groups (>5% of rows) go to train first.
    large_keys = [k for k, v in groups.items() if len(v) > 0.05 * total]
    small_keys = [k for k in groups if k not in large_keys]

    rng = random.Random(seed)
    rng.shuffle(small_keys)

    train_idx, val_idx, test_idx = [], [], []

    for k in large_keys:
        train_idx.extend(groups[k])

    for k in small_keys:
        if len(train_idx) < train_target:
            train_idx.extend(groups[k])
        elif len(val_idx) < val_target:
            val_idx.extend(groups[k])
        else:
            test_idx.extend(groups[k])

    return (
        df.loc[train_idx].reset_index(drop=True),
        df.loc[val_idx].reset_index(drop=True),
        df.loc[test_idx].reset_index(drop=True),
    )


def mark_hard(test: pd.DataFrame) -> pd.DataFrame:
    def is_hard(row):
        smi = row["SMILES"]
        mol = Chem.MolFromSmiles(smi)
        if "@" in smi or "/" in smi or "\\" in smi:
            return True
        if Chem.rdmolops.GetFormalCharge(mol) != 0:
            return True
        if mol.GetRingInfo().NumRings() >= 4:
            return True
        return False

    return test[test.apply(is_hard, axis=1)]


def main():
    df = clean(load_raw())
    train, val, test = scaffold_split(df, seed=0)
    hard = mark_hard(test)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    train.to_csv(OUT_DIR / "train.csv", index=False)
    val.to_csv(OUT_DIR / "val.csv", index=False)
    test.to_csv(OUT_DIR / "test.csv", index=False)
    hard.to_csv(OUT_DIR / "hard.csv", index=False)

    total = len(train) + len(val) + len(test)
    print(f"Cleaned: {total} molecules from {len(load_raw())} raw rows")
    print(f"Train: {len(train)} ({len(train)/total:.1%})")
    print(f"Val:   {len(val)} ({len(val)/total:.1%})")
    print(f"Test:  {len(test)} ({len(test)/total:.1%})")
    print(f"Hard:  {len(hard)} (subset of test)")


if __name__ == "__main__":
    main()
