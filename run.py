"""Each stage runs in a fresh process to release GPU memory."""
import importlib.metadata
from pathlib import Path
import subprocess
import sys
import time
from zipfile import ZipFile, ZIP_DEFLATED
import task
import score

W = Path("work")
W.mkdir(exist_ok=True)


def rows(path):
    data, bad = score.read_jsonl(path)
    assert data and not bad, path
    return data


def run(*args):
    print(time.strftime("%H:%M:%S"), *args, flush=True)
    subprocess.run([sys.executable, "-u", *map(str, args)], check=True)


def train(name):
    marker = W/"pairs.jsonl" if name == "pairs" else W/name/"stats.json"
    if not marker.exists():
        run("train.py", name)
    assert marker.exists()


def evaluate(name, test=False):
    key = "test_inputs" if test else "dev"
    source = f"data/{key}.jsonl"
    base = name in ("base", "few")
    adapter = "none" if base else W/name
    suffix = "" if task.HW == 3 and not base else "_" + name
    output = Path(f"test_answers{suffix}.jsonl") if test else W/f"dev_{name}.jsonl"
    if not output.exists():
        run("predict.py", "--adapter", adapter, "--input", source, "--output", output,
            "--resume", *(["--few"] if name == "few" else []))
    data, refs = rows(output), rows(source)
    assert [r["id"] for r in data] == [r["id"] for r in refs]
    if test:
        if task.HW == 3:
            share = sum(score.norm_calls(x["calls"]) is not None for x in data)/len(data)
        else:
            assert all(score.extract_answer(x["text"]) == x["answer"] for x in data)
            share = sum(x["answer"] is not None for x in data)/len(data)
        print(output, len(data), f"формат {share:.2%}", "⚠ ниже 95%" if share < .95 and not base else "")
        return share
    result = score.score(data, refs)
    print(name, "dev", result["accuracy"], flush=True)
    return result["accuracy"]


def pack(selected):
    with ZipFile(f"HW{task.HW}_result.zip", "w", ZIP_DEFLATED) as z:
        for pattern in ("*.py", "requirements.txt", "README.md", "report.md", "experiments.csv",
                        "test_answers*.jsonl", "reward_curve.png"):
            for path in Path(".").glob(pattern):
                z.write(path, "repo/"+path.name)
        for name in selected:
            for file in ("adapter_model.safetensors", "adapter_config.json"):
                z.write(W/name/file, f"adapters/{name}/{file}")
        for path in W.rglob("*"):
            if path.is_file() and path.suffix in (".json", ".jsonl", ".length", ""):
                z.write(path, "diagnostics/"+str(path.relative_to(W)))


def main():
    packages = ["torch", "transformers", "trl", "peft", "datasets", "accelerate", "bitsandbytes", "fla-core"]
    installed = []
    for package in packages:
        try:
            installed.append(package + "==" + importlib.metadata.version(package))
        except importlib.metadata.PackageNotFoundError:
            pass
    (W/"versions").write_text("\n".join(installed))
    evaluate("base")
    evaluate("base", True)
    if task.HW == 3:
        evaluate("few")
        scores = {}
        for name in task.VARIANTS:
            train(name)
            scores[name] = evaluate(name)
        winner = max(scores, key=scores.get)
        (W/"winner").write_text(winner)
        selected = [winner]
        print("Лучший на dev", winner)
        evaluate(winner, True)
    else:
        train("pairs")
        selected = ["dpo", "grpo"]
        for name in selected + ["beta03"]:
            train(name)
            evaluate(name)
            if name in selected:
                evaluate(name, True)
    run("report.py")
    pack(selected)
    print("Готово", Path(f"HW{task.HW}_result.zip").resolve())


if __name__ == "__main__":
    main()
