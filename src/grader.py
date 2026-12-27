"""Structure-match grader for SMILES-to-IUPAC predictions.

Turns predicted IUPAC names back into molecules with OPSIN (via
py2opsin), then checks with RDKit whether each one is the same
molecule as the input SMILES. Comparing structures instead of
strings means any valid name for the right molecule counts as
correct, not just PubChem's spelling.

"""

from py2opsin import py2opsin
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs

def canon(smi):
    m = Chem.MolFromSmiles(smi) if smi else None
    return Chem.MolToSmiles(m) if m else None

def structure_match(names, smiles):
    parsed = py2opsin(list(names))
    return [bool(p) and canon(p) == canon(s) for p, s in zip(parsed, smiles)]

def tanimoto(names, smiles):
    parsed = py2opsin(list(names))
    results = []
    for p, s in zip(parsed, smiles):
        mol_pred = Chem.MolFromSmiles(p) if p else None
        mol_true = Chem.MolFromSmiles(s) if s else None
        if mol_pred is None or mol_true is None:
            results.append(0.0)
            continue
        fp_pred = AllChem.GetMorganFingerprintAsBitVect(mol_pred, 2, nBits=2048)
        fp_true = AllChem.GetMorganFingerprintAsBitVect(mol_true, 2, nBits=2048)
        results.append(DataStructs.TanimotoSimilarity(fp_pred, fp_true))
    return results

