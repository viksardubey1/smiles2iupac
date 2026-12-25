"""Structure-match grader for SMILES-to-IUPAC predictions.

Turns predicted IUPAC names back into molecules with OPSIN (via
py2opsin), then checks with RDKit whether each one is the same
molecule as the input SMILES. Comparing structures instead of
strings means any valid name for the right molecule counts as
correct, not just PubChem's spelling.

Run directly (python src/check.py) to test the grader on a few
names whose structures are known.
"""

from py2opsin import py2opsin
from rdkit import Chem

def canon(smi):
    m = Chem.MolFromSmiles(smi) if smi else None
    return Chem.MolToSmiles(m) if m else None

def structure_match(names, smiles):
    parsed = py2opsin(list(names))
    return [bool(p) and canon(p) == canon(s) for p, s in zip(parsed, smiles)]

if __name__ == "__main__":
    known = [("ethanol", "CCO"), ("benzene", "c1ccccc1"),
             ("acetic acid", "CC(=O)O"), ("propan-2-ol", "CC(C)O"),
             ("methylbenzene", "Cc1ccccc1")]
    names, smis = zip(*known)
    print(structure_match(names, smis))
