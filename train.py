import argparse
import json
import time
import torch
from peft import get_peft_model, prepare_model_for_kbit_training
from transformers import Trainer, TrainingArguments
from common import WORK, model, tokenizer, read, lora, options, fit, write
from task import VARIANTS, training, prompt, compact


def encode(tok, x):
    prefix = tok.encode(prompt(tok, x), add_special_tokens=False)
    answer = tok.encode(compact(x["answers"]), add_special_tokens=False) + [tok.eos_token_id]
    return dict(input_ids=prefix+answer, labels=[-100]*len(prefix)+answer)


def train(name):
    rank, targets, quant = VARIANTS[name]
    tok = tokenizer()
    tok.padding_side = "right"
    rows = [encode(tok, x) for x in training(read("data/train.jsonl"))]

    def collate(items):
        batch = tok.pad([dict(input_ids=x["input_ids"]) for x in items], return_tensors="pt")
        width = batch.input_ids.shape[1]
        batch["labels"] = torch.tensor([x["labels"]+[-100]*(width-len(x["labels"])) for x in items])
        return batch

    args = TrainingArguments(**options(name), learning_rate=1.5e-4, per_device_train_batch_size=2,
                             gradient_accumulation_steps=4, remove_unused_columns=False)
    m = model(quant=quant)
    if quant:
        m = prepare_model_for_kbit_training(m, use_gradient_checkpointing=False)
    m.config.use_cache = False
    m = get_peft_model(m, lora(rank, targets))
    m.print_trainable_parameters()
    trainer = Trainer(model=m, args=args, train_dataset=rows, data_collator=collate)
    stats = fit(trainer, name, time.monotonic(), n=len(rows), rank=rank, quant=quant)
    write(WORK/name/"stats.json", json.dumps(stats))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name", choices=VARIANTS)
    train(p.parse_args().name)
