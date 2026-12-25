"""Fetch IUPAC names and SMILES for random PubChem compounds.

Samples N_CIDS random compound IDs (CIDs) and saves each batch of BATCH
results to data/raw/. Reruns skip saved batches. Many CIDs have no
record, so batches can return fewer than BATCH rows.
"""
import io, random, time
from pathlib import Path
import pandas as pd, requests
from tqdm import tqdm

# What it fetches: IUPAC name, SMILES, heavy atom count (used to filter by size)
URL = ("https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/property/"
       "IUPACName,IsomericSMILES,HeavyAtomCount/CSV")
OUT = Path("data/raw")
N_CIDS, BATCH, MAX_CID = 65000, 100, 170_000_000
SEED = 0  # same random CIDs every run, so the dataset is reproducible

def fetch(cids):
    r = requests.post(URL, data={"cid": ",".join(map(str, cids))}, timeout=60)
    if r.status_code != 200:
        return None
    return pd.read_csv(io.StringIO(r.text))

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    random.seed(SEED)
    cids = random.sample(range(1, MAX_CID), N_CIDS)
    batches = [cids[i:i + BATCH] for i in range(0, N_CIDS, BATCH)]
    for i, b in enumerate(tqdm(batches)):
        path = OUT / f"batch_{i:04d}.csv"
        if path.exists():
            continue  # one CSV per batch in data/raw/; rerunning skips saved ones
        df = fetch(b)
        if df is None:
            print(f"batch {i} failed")
        else:
            if i == 0:
                print(df.columns.tolist(), len(df))
            df.to_csv(path, index=False)
        time.sleep(0.25)  # stays under PubChem's limit of 5 requests per second