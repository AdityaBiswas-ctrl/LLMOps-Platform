"""DVC stage 2: LoRA fine-tune the base model; track the run in MLflow."""
import json

import mlflow
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq,
                          Trainer, TrainingArguments)

from src.common import build_prompt
from src.config import ROOT, load_params


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def main():
    cfg = load_params()
    tok = AutoTokenizer.from_pretrained(cfg["model"]["base"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    max_len = cfg["train"]["max_len"]

    def encode(row):
        prompt = tok(build_prompt(row["instruction"]), add_special_tokens=False)["input_ids"]
        answer = tok(row["response"] + tok.eos_token, add_special_tokens=False)["input_ids"]
        ids = (prompt + answer)[:max_len]
        labels = ([-100] * len(prompt) + answer)[:max_len]  # loss only on the answer
        return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}

    proc = ROOT / "data" / "processed"
    cols = ["instruction", "response"]
    train = Dataset.from_list(load_jsonl(proc / "train.jsonl")).map(encode, remove_columns=cols)
    test = Dataset.from_list(load_jsonl(proc / "test.jsonl")).map(encode, remove_columns=cols)

    model = AutoModelForCausalLM.from_pretrained(cfg["model"]["base"])
    lora = cfg["lora"]
    model = get_peft_model(model, LoraConfig(
        r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
        target_modules="all-linear", task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    out_dir = ROOT / cfg["model"]["adapter_dir"]
    args = TrainingArguments(
        output_dir=str(ROOT / "models" / "checkpoints"),
        num_train_epochs=cfg["train"]["epochs"],
        per_device_train_batch_size=cfg["train"]["batch_size"],
        learning_rate=cfg["train"]["lr"],
        logging_steps=10, eval_strategy="epoch", save_strategy="no",
        report_to=["mlflow"])

    mlflow.set_experiment(cfg["mlflow"]["experiment"])
    with mlflow.start_run():
        mlflow.log_params({"base_model": cfg["model"]["base"],
                           **{f"lora_{k}": v for k, v in lora.items()},
                           **{f"train_{k}": v for k, v in cfg["train"].items()}})
        trainer = Trainer(model=model, args=args, train_dataset=train, eval_dataset=test,
                          data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100))
        trainer.train()
        mlflow.log_metric("final_eval_loss", trainer.evaluate()["eval_loss"])
        model.save_pretrained(out_dir)
        tok.save_pretrained(out_dir)
        mlflow.log_artifacts(str(out_dir), artifact_path="lora-adapter")
    print(f"adapter saved to {out_dir}")


if __name__ == "__main__":
    main()
