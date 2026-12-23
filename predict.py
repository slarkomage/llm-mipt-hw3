import argparse
import torch
from pathlib import Path
import task
from common import read, lines, model, tokenizer, generate


def predict(adapter, source, output, batch=16, few=False, resume=False):
    data = read(source)
    tok = tokenizer()
    shots = task.examples(read("data/train.jsonl")) if few else ()
    ordered = sorted([(task.prompt(tok, x, shots), i) for i, x in enumerate(data)], key=lambda t: len(t[0]))
    cache = Path(str(output) + ".partial")
    done = read(cache) if resume and cache.exists() else []
    assert [x["id"] for x in done] == [data[i]["id"] for _, i in ordered[:len(done)]]
    m = model(adapter).eval()
    pos = len(done)
    while pos < len(data):
        chunk = ordered[pos:pos+batch]
        try:
            responses = generate(m, tok, [p for p, _ in chunk])
        except torch.cuda.OutOfMemoryError:
            if batch == 1:
                raise
            batch = max(1, batch//2)
            print("Уменьшаем batch до", batch)
            continue
        for (_, i), (text, size) in zip(chunk, responses, strict=True):
            done.append(dict(task.parse(data[i], text), tokens=size))
        pos = len(done)
        if resume:
            lines(cache, done)
        print(f"{output}  {pos}/{len(data)}", flush=True)
    by_id = {x["id"]: x for x in done}
    assert len(by_id) == len(data)
    if resume:
        Path(str(output)+".length").write_text(str(sum(x["tokens"] for x in done)/len(done)))
    for row in done:
        del row["tokens"]
    lines(output, [by_id[x["id"]] for x in data])
    cache.unlink(missing_ok=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--few", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    predict(args.adapter, args.input, args.output, args.batch, args.few, args.resume)
