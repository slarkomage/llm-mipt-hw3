import json
import os
import time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from peft import LoraConfig, PeftModel
from task import LIMIT

BASE = os.environ.get("LOCAL_QWEN", "Qwen/Qwen3.5-0.8B")
GPU = torch.cuda.is_available()
DEVICE = "cuda" if GPU else "cpu"
WORK = Path("work")
WORK.mkdir(exist_ok=True)
set_seed(42)


def read(path):
    with open(path, encoding="utf8") as f:
        return [json.loads(x) for x in f if x.strip()]


def write(path, data):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(data, encoding="utf8")
    tmp.replace(path)


def lines(path, rows):
    write(path, "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows))


def tokenizer():
    tok = AutoTokenizer.from_pretrained(BASE, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def model(adapter="none", quant=False):
    kwargs = dict(dtype=torch.float32)
    if quant:
        from transformers import BitsAndBytesConfig
        kwargs.update(device_map={"": 0}, quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16))
    m = AutoModelForCausalLM.from_pretrained(BASE, **kwargs)
    if adapter != "none":
        m = PeftModel.from_pretrained(m, str(adapter))
    if not quant:
        m.to(DEVICE)
    return m


def lora(rank=16, targets="all-linear"):
    return LoraConfig(r=rank, lora_alpha=2*rank, target_modules=targets,
                      lora_dropout=0.0, bias="none", task_type="CAUSAL_LM")


@torch.inference_mode()
def generate(m, tok, texts, k=1, limit=LIMIT):
    inputs = tok(texts, padding=True, add_special_tokens=False, return_tensors="pt").to(DEVICE)
    opts = dict(do_sample=k > 1, num_return_sequences=k, max_new_tokens=limit,
                pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, use_cache=True)
    if k > 1:
        opts.update(temperature=0.8, top_p=0.95, top_k=0)
    with torch.autocast("cuda", dtype=torch.float16, enabled=GPU):
        out = m.generate(**inputs, **opts)[:, inputs.input_ids.shape[1]:].cpu()
    texts = tok.batch_decode(out, skip_special_tokens=True)
    return list(zip(texts, (out != tok.pad_token_id).sum(1).tolist()))


def options(name):
    if GPU:
        torch.cuda.reset_peak_memory_stats()
    return dict(output_dir=str(WORK/name), num_train_epochs=1, seed=42, fp16=GPU, bf16=False,
                use_cpu=not GPU, logging_steps=1, save_strategy="no", report_to="none",
                activation_checkpointing=False, optim="adamw_torch", warmup_steps=0.05,
                dataloader_pin_memory=GPU, skip_memory_metrics=True)


def fit(trainer, name, start, **meta):
    trainer.train()
    if GPU:
        torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    path = WORK/name
    trainer.model.save_pretrained(path, save_embedding_layers=False)
    stats = dict(name=name, train_minutes=round(elapsed/60, 3),
                 peak_memory_gb=round(torch.cuda.max_memory_allocated()/1e9, 3) if GPU else 0,
                 gpu=torch.cuda.get_device_name() if GPU else "CPU",
                 trainable_params=sum(p.numel() for p in trainer.model.parameters() if p.requires_grad),
                 steps=trainer.state.global_step, **meta)
    write(path/"history.json", json.dumps(trainer.state.log_history))
    print(stats)
    return stats
