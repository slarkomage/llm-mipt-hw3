import json
import random

HW = 3
LIMIT = 224
VARIANTS = {"r8": (8, "all-linear", False), "r16": (16, "all-linear", False),
            "attn": (16, ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj"], False),
            "qlora": (16, "all-linear", True)}
N = 2000


def compact(data):
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


def request(row):
    return "Tools: " + compact(row["tools"]) + "\nRequest: " + row["query"]


def prompt(tok, row, shots=()):
    messages = [dict(role="system", content=(
        'Select the correct tool calls. Return a JSON list only. Format: [ {"name": "tool_name", "arguments": {"arg_name": "value"}} ] '
        'Use only listed tools and their exact parameter names and types. '
        'If the required tool is missing, return []. No explanation.'))]
    for example in shots:
        messages.extend([dict(role="user", content=request(example)),
                         dict(role="assistant", content=compact(example["answers"]))])
    messages.append(dict(role="user", content=request(row)))
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def negative(x):
    names = {call["name"] for call in x["answers"]}
    return dict(x, tools=[t for t in x["tools"] if t["name"] not in names], answers=[])


def examples(rows):
    by_id = {x["id"]: x for x in rows}
    return [by_id["tr_1755"], by_id["tr_2124"], negative(by_id["tr_2893"])]


def training(rows):
    rng = random.Random(42)
    rows = rng.sample(rows, N)
    indices = rng.sample([i for i, x in enumerate(rows) if negative(x)["tools"]], N // 5)
    for i in indices:
        rows[i] = negative(rows[i])
    return rows


def parse(row, text):
    from score import norm_calls
    try:
        calls = json.loads(text.strip())
        if norm_calls(calls) is None:
            calls = None
    except (ValueError, RecursionError):
        calls = None
    return dict(id=row["id"], calls=calls)
