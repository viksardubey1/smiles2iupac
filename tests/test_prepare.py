"""Tests for src/prepare.py data cleaning and scaffold splitting."""

import os
import tempfile
import pandas as pd
import pytest
from rdkit import Chem
from rdkit.Chem.Scaffolds.MurckoScaffold import MurckoScaffoldSmiles


@pytest.fixture
def splits(tmp_path):
    """Run prepare.py on the real data/raw/ batches, writing to tmp_path."""
    from prepare import load_raw, clean, scaffold_split, mark_hard

    df = clean(load_raw())
    train, val, test = scaffold_split(df, seed=0)
    hard = mark_hard(test)

    for name, frame in [("train", train), ("val", val), ("test", test), ("hard", hard)]:
        frame.to_csv(tmp_path / f"{name}.csv", index=False)

    return {
        "train": train,
        "val": val,
        "test": test,
        "hard": hard,
        "all": pd.concat([train, val, test], ignore_index=True),
    }


# --- Cleaning constraints ---

class TestCleaning:
    def test_no_missing_names(self, splits):
        assert splits["all"]["IUPACName"].notna().all()
        assert (splits["all"]["IUPACName"] != "").all()

    def test_no_mixtures(self, splits):
        assert not splits["all"]["SMILES"].str.contains(r"\.", regex=False).any()

    def test_max_heavy_atoms(self, splits):
        assert (splits["all"]["HeavyAtomCount"] <= 40).all()

    def test_all_smiles_parseable(self, splits):
        for smi in splits["all"]["SMILES"]:
            assert Chem.MolFromSmiles(smi) is not None, f"Unparseable: {smi}"

    def test_no_duplicate_canonical_smiles(self, splits):
        canon = splits["all"]["SMILES"].apply(
            lambda s: Chem.MolToSmiles(Chem.MolFromSmiles(s))
        )
        assert not canon.duplicated().any()


# --- Scaffold split constraints ---

class TestScaffoldSplit:
    def _scaffolds(self, df):
        scaffs = set()
        for smi in df["SMILES"]:
            mol = Chem.MolFromSmiles(smi)
            scaff = MurckoScaffoldSmiles(mol=mol, includeChirality=False)
            if scaff:
                scaffs.add(scaff)
        return scaffs

    def test_no_scaffold_overlap_train_val(self, splits):
        assert self._scaffolds(splits["train"]).isdisjoint(self._scaffolds(splits["val"]))

    def test_no_scaffold_overlap_train_test(self, splits):
        assert self._scaffolds(splits["train"]).isdisjoint(self._scaffolds(splits["test"]))

    def test_no_scaffold_overlap_val_test(self, splits):
        assert self._scaffolds(splits["val"]).isdisjoint(self._scaffolds(splits["test"]))

    def test_split_ratios_approximate(self, splits):
        total = len(splits["all"])
        train_frac = len(splits["train"]) / total
        val_frac = len(splits["val"]) / total
        test_frac = len(splits["test"]) / total
        assert 0.70 <= train_frac <= 0.90, f"train fraction {train_frac:.2f}"
        assert 0.05 <= val_frac <= 0.15, f"val fraction {val_frac:.2f}"
        assert 0.05 <= test_frac <= 0.15, f"test fraction {test_frac:.2f}"

    def test_all_rows_accounted_for(self, splits):
        from prepare import load_raw, clean
        df = clean(load_raw())
        assert len(splits["all"]) == len(df)

    def test_scaffold_only_in_one_split(self, splits):
        """Every non-empty scaffold must appear in exactly one split."""
        for split_name in ("train", "val", "test"):
            other_names = [n for n in ("train", "val", "test") if n != split_name]
            mine = self._scaffolds(splits[split_name])
            for other_name in other_names:
                theirs = self._scaffolds(splits[other_name])
                overlap = mine & theirs
                assert not overlap, f"{split_name} & {other_name} share: {overlap}"


# --- Hard set constraints ---

class TestHardSet:
    def test_hard_is_subset_of_test(self, splits):
        hard_idx = set(splits["hard"].index)
        test_idx = set(splits["test"].index)
        assert hard_idx.issubset(test_idx)

    def test_hard_molecules_have_qualifying_features(self, splits):
        for _, row in splits["hard"].iterrows():
            smi = row["SMILES"]
            mol = Chem.MolFromSmiles(smi)
            has_stereo = ("@" in smi or "/" in smi or "\\" in smi)
            has_charge = Chem.rdmolops.GetFormalCharge(mol) != 0
            ring_count = mol.GetRingInfo().NumRings()
            assert has_stereo or has_charge or ring_count >= 4, (
                f"{smi} doesn't qualify as hard"
            )

    def test_all_qualifying_test_molecules_in_hard(self, splits):
        hard_smiles = set(splits["hard"]["SMILES"])
        for _, row in splits["test"].iterrows():
            smi = row["SMILES"]
            mol = Chem.MolFromSmiles(smi)
            has_stereo = ("@" in smi or "/" in smi or "\\" in smi)
            has_charge = Chem.rdmolops.GetFormalCharge(mol) != 0
            ring_count = mol.GetRingInfo().NumRings()
            if has_stereo or has_charge or ring_count >= 4:
                assert smi in hard_smiles, f"{smi} should be in hard set"


# --- Determinism ---

class TestDeterminism:
    def test_same_seed_same_split(self):
        from prepare import load_raw, clean, scaffold_split
        df = clean(load_raw())
        t1, v1, s1 = scaffold_split(df, seed=0)
        t2, v2, s2 = scaffold_split(df, seed=0)
        pd.testing.assert_frame_equal(t1.reset_index(drop=True), t2.reset_index(drop=True))
        pd.testing.assert_frame_equal(v1.reset_index(drop=True), v2.reset_index(drop=True))
        pd.testing.assert_frame_equal(s1.reset_index(drop=True), s2.reset_index(drop=True))
