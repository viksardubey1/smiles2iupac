"""Tests for the structure-match grader."""

import pytest
from grader import canon, structure_match


# Correct name-SMILES pairs: structure_match should return [True]
@pytest.mark.parametrize("name, smi", [
    ("ethanol", "CCO"),
    ("acetic acid", "CC(=O)O"),
    ("methylbenzene", "Cc1ccccc1"),
    ("propan-2-ol", "CC(C)O"),
    ("2-propanol", "CC(C)O"),
    ("benzene", "C1=CC=CC=C1"),
])
def test_correct_pairs(name, smi):
    assert structure_match([name], [smi]) == [True]


# Wrong or invalid pairs: structure_match should return [False]
@pytest.mark.parametrize("name, smi", [
    ("ethanol", "CC(C)O"),
    ("(R)-butan-2-ol", "CCC(C)O"),
    ("not a real name", "CCO"),
    ("", "CCO"),
])
def test_incorrect_pairs(name, smi):
    assert structure_match([name], [smi]) == [False]


# canon returns None for invalid or empty SMILES
@pytest.mark.parametrize("bad_smi", ["not_smiles", ""])
def test_canon_returns_none(bad_smi):
    assert canon(bad_smi) is None
