"""Small forward/backward pass before long runs."""
import torch
from common import GPU, model, tokenizer, read, lora, generate
import task
import train
from peft import get_peft_model, prepare_model_for_kbit_training

if not GPU:
    raise RuntimeError("Выберите T4 в настройках среды выполнения Colab.")
print(torch.__version__, torch.cuda.get_device_name())
tok = tokenizer()
x = read("data/train.jsonl")[0]
quant = task.HW == 3
m = model(quant=quant)
if quant:
    m = prepare_model_for_kbit_training(m, use_gradient_checkpointing=False)
    sample = train.encode(tok, x)
else:
    text = task.prompt(tok, x)
    sample = dict(input_ids=tok.encode(text, add_special_tokens=False)+tok.encode("#### 42"))
    sample["labels"] = [-100]*(len(sample["input_ids"])-2)+sample["input_ids"][-2:]
m = get_peft_model(m, lora()).train()
m.print_trainable_parameters()
with torch.autocast("cuda", dtype=torch.float16):
    loss = m(**{k: torch.tensor([v], device="cuda") for k,v in sample.items()}, use_cache=False).loss
assert torch.isfinite(loss), loss
loss.backward()
assert any(p.grad is not None for p in m.parameters() if p.requires_grad)
print("GPU OK. Loss", loss.item())
