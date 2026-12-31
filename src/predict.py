"""Generate IUPAC predictions from a LoRA-adapted model."""

import argparse
from pathlib import Path

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
PRED_DIR = Path(__file__).resolve().parent.parent / "preds"
CKPT_DIR = Path(__file__).resolve().parent.parent / "checkpoints" / "sft"
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
SYSTEM_MSG = "Give the IUPAC name of this molecule."


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default=str(DATA_DIR / "val.csv"))
    parser.add_argument("--adapter", default=str(CKPT_DIR))
    parser.add_argument("--out", default=None)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    if args.out is None:
        split_name = Path(args.split).stem
        args.out = str(PRED_DIR / f"sft_{split_name}.csv")

    device = "mps" if torch.backends.mps.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.float32,
    )
    model = PeftModel.from_pretrained(base_model, args.adapter)
    model = model.merge_and_unload()
    model.to(device)
    model.eval()

    df = pd.read_csv(args.split)
    smiles_list = df["SMILES"].tolist()

    predictions = []
    for i in range(0, len(smiles_list), args.batch_size):
        batch_smiles = smiles_list[i : i + args.batch_size]
        prompts = []
        for smi in batch_smiles:
            msgs = [
                {"role": "system", "content": SYSTEM_MSG},
                {"role": "user", "content": smi},
            ]
            prompts.append(
                tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            )
        inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(device)
        prompt_len = inputs["input_ids"].shape[1]
        with torch.no_grad():
            out = model.generate(
                **inputs,
                max_new_tokens=128,
                do_sample=False,
            )
        for seq in out:
            text = tokenizer.decode(seq[prompt_len:], skip_special_tokens=True)
            predictions.append(text.strip())
        print(f"  {min(i + args.batch_size, len(smiles_list))}/{len(smiles_list)}")

    PRED_DIR.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame({"CID": df["CID"], "prediction": predictions})
    result.to_csv(args.out, index=False)
    print(f"Saved {len(result)} predictions to {args.out}")


if __name__ == "__main__":
    main()
