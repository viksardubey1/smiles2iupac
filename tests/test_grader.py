"""Tests for the structure-match grader."""

import pytest
from grader import canon, structure_match, tanimoto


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


# Tanimoto: exact match gives 1.0
def test_tanimoto_exact():
    assert tanimoto(["ethanol"], ["CCO"]) == [1.0]


# Tanimoto: wrong but parseable name scores between 0 and 1
def test_tanimoto_wrong_but_parseable():
    # propan-1-ol vs propan-2-ol: similar but not identical
    score = tanimoto(["propan-1-ol"], ["CC(C)O"])[0]
    assert 0 < score < 1, f"expected (0,1), got {score}"


# Tanimoto: unparseable name gives 0
def test_tanimoto_unparseable():
    assert tanimoto(["not a real name"], ["CCO"]) == [0.0]
