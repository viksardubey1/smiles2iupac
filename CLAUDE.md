# SMILES-to-IUPAC with GRPO

## Goal
Given a molecule as a SMILES string, generate its IUPAC name.
Stage 1: LoRA SFT on Qwen2.5-0.5B-Instruct with TRL SFTTrainer.
Stage 2: GRPO from the SFT checkpoint with a chemistry-checked reward.
The point is the verifiable reward, not beating STOUT V2.

## Data
- Labels from PubChem PUG-REST:
  compound/cid/<CIDs>/property/IUPACName,SMILES/csv
- At most 5 requests per second. Batches of 100 CIDs, each saved to
  its own file in data/raw/ so the fetch can resume.
- Check column names on the first batch (SMILES vs IsomericSMILES).
- PubChem names come from OpenEye Lexichem, so SFT learns one style.
- Cap molecules near 40 heavy atoms.
- Split train/val/test by Bemis-Murcko scaffold, never randomly.
- Hard set: stereochemistry, charges or 4+ rings. Never train on it.
- Never read or tune on the test set during development.

## Grading rules
- Structure match is the main metric: RDKit canonical SMILES of
  OPSIN(name) equals canonical SMILES of the input.
- Never use exact string match as the main metric or reward.
- Also report exact match, parse rate and Tanimoto similarity.
- Call py2opsin with lists of names, not one at a time. It returns
  False when it can't parse a name.
- Evals use greedy decoding and fixed seeds. Record every setting.
- Report bootstrap 95% intervals (1,000 resamples). GRPO beats SFT
  only if the interval for the difference excludes 0.
- Break results down by molecule size and ring count.
- PubChem's own names should score near 100%. If not, fix the grader
  before training.

## Reward (GRPO)
- 1.0 if OPSIN(name) is the same structure as the input
- 0.5 x Tanimoto(OPSIN(name), input) if it parses but differs
- 0 if OPSIN can't parse it
- G = 4 to 8 completions per prompt, temperature above 0

## Layout
- data/raw/   PubChem batches (gitignored)
- src/        code
- tests/      pytest tests for the grader and data steps

## Setup
python -m venv .venv && source .venv/bin/activate
pip install rdkit py2opsin requests pandas tqdm
Java 8+ is required for OPSIN.

## Working with me
- I write src/reward.py, the GRPO training loop and the eval metrics
  myself. Review them and suggest fixes, but don't rewrite them.
- Explain changes briefly and define any symbol you use.
- Run tests after changes and show failures instead of hiding them.
- Ask before installing new packages or deleting data.