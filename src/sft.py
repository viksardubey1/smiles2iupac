"""LoRA SFT on Qwen2.5-0.5B-Instruct for SMILES-to-IUPAC."""

import argparse
from pathlib import Path

import pandas as pd
import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CKPT_DIR = Path(__file__).resolve().parent.parent / "checkpoints" / "sft"
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
SYSTEM_MSG = "Give the IUPAC name of this molecule."


def build_dataset(csv_path, limit=None):
    df = pd.read_csv(csv_path)
    if limit:
        df = df.head(limit)
    records = []
    for _, row in df.iterrows():
        records.append({
            "prompt": [
                {"role": "system", "content": SYSTEM_MSG},
                {"role": "user", "content": row["SMILES"]},
            ],
            "completion": [
                {"role": "assistant", "content": row["IUPACName"]},
            ],
        })
    return Dataset.from_list(records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    val_limit = args.limit // 10 if args.limit else 500
    train_ds = build_dataset(DATA_DIR / "train.csv", limit=args.limit)
    val_ds = build_dataset(DATA_DIR / "val.csv", limit=val_limit)
    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.float32,
    )

    lora_config = LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )

    training_args = SFTConfig(
        output_dir=str(CKPT_DIR),
        num_train_epochs=1,
        learning_rate=2e-4,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=4,
        max_length=256,
        seed=0,
        bf16=False,
        fp16=False,
        eval_strategy="steps",
        eval_steps=500,
        save_strategy="steps",
        save_steps=500,
        save_total_limit=2,
        logging_steps=50,
        report_to="none",
        gradient_checkpointing=False,
        dataloader_pin_memory=False,
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        peft_config=lora_config,
        processing_class=tokenizer,
    )

    trainer.train()
    trainer.save_model(str(CKPT_DIR))
    tokenizer.save_pretrained(str(CKPT_DIR))
    print(f"Saved adapter to {CKPT_DIR}")


if __name__ == "__main__":
    main()
