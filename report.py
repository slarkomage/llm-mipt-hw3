import csv
import json
from run import W, rows
from score import score
from task import VARIANTS

refs = rows("data/dev.jsonl")
results = {}
info = {}
table = ["|Модель|Параметры|Минуты|ГБ|Dev|Имена|Есть инструмент|Нет инструмента|",
         "|---|---:|---:|---:|---:|---:|---:|---:|"]
with open("experiments.csv", "w", newline="") as f:
    out = csv.writer(f)
    out.writerow("name trainable_params train_minutes peak_memory_gb dev_accuracy".split())
    for name in ["base", "few", *VARIANTS]:
        pred = rows(W/f"dev_{name}.jsonl")
        result = results[name] = score(pred, refs)
        stats = info[name] = json.loads((W/name/"stats.json").read_text()) if name in VARIANTS else {}
        values = [stats.get(k, 0) for k in ("trainable_params", "train_minutes", "peak_memory_gb")]
        out.writerow([name, *values, result["accuracy"]])
        metrics = [result["accuracy"], result["name_accuracy"], *(g[0] for g in result["by_group"].values())]
        table.append("|" + "|".join([name, *map(str, values), *(f"{v:.1%}" for v in metrics)]) + "|")

print("\n".join(table))
