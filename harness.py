"""Eval harness for MMLU answers with rationales.

Every function here is built step by step in notebooks 1 to 3.
Notebook 4 and run_evals.py import them from this file.
"""
import hashlib
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from openai import OpenAI
from pydantic import create_model
from scipy.stats import binomtest, wilcoxon
from tqdm.auto import tqdm

_ROOT = Path(__file__).parent
_DATA = _ROOT / "data"
PROMPTS = _ROOT / "prompts"
RUNS = _ROOT / "output" / "runs"


def load_split(name):
    """Load a split saved by notebook 1: calibration or regression."""
    return pd.read_json(_DATA / f"mmlu_{name}.jsonl", lines=True, dtype={"id": str})


# Notebook 1: the system under test

DEFAULT_MODEL = "gpt-4.1-mini"  # Any chat model works. Swap freely.

@lru_cache
def openai_client():
    return OpenAI()

def call_model(messages, model=DEFAULT_MODEL, temperature=0.0, **kwargs):
    """One entry point for every free text model call in this workshop."""
    if model.startswith("claude"):
        from anthropic import Anthropic

        system = ""
        chat = []
        for message in messages:
            if message["role"] == "system":
                system = message["content"]
            else:
                chat.append(message)
        # Anthropic SDK 1.x dropped temperature from messages.create(); current Claude models ignore it.
        # Thinking is off: hidden reasoning can eat the whole token budget and return no text.
        # Our judges write their reason into the reply, where we can read it.
        response = Anthropic().messages.create(
            model=model,
            system=system,
            messages=chat,
            max_tokens=kwargs.pop("max_tokens", 1024),
            thinking={"type": "disabled"},
        )
        return "".join(block.text for block in response.content if block.type == "text")

    response = openai_client().chat.completions.create(
        model=model, messages=messages, temperature=temperature, **kwargs
    )
    return response.choices[0].message.content

LETTERS = "ABCD"

def load_prompt(name, version=None):
    """Load a prompt by name. Latest version wins unless you pin one."""
    candidates = sorted(PROMPTS.glob(f"{name}_v*.json"))
    if version is not None:
        candidates = [p for p in candidates if p.stem.endswith(version)]
    if not candidates:
        raise FileNotFoundError(f"No prompt named {name!r} version {version!r}")
    return json.loads(candidates[-1].read_text())

def format_question(row):
    options = "\n".join(f"{letter}. {choice}" for letter, choice in zip(LETTERS, row["choices"]))
    return f"{row['question']}\n\n{options}"

def render(prompt, row):
    return [
        {"role": "system", "content": prompt["system"]},
        {"role": "user", "content": prompt["user_template"].format(question=format_question(row))},
    ]

def answer_schema(prompt):
    """Field order is generation order, so the prompt file owns it."""
    types = {"rationale": str, "answer": Literal["A", "B", "C", "D"]}
    return create_model("Answer", **{field: (types[field], ...) for field in prompt["fields"]})

def answer_question(row, prompt, model=DEFAULT_MODEL, max_tokens=600):
    """Answer one question. Never raise: a failed call is a scored outcome, not a crash."""
    record = {"id": row["id"], "answer": None, "rationale": "", "valid": False,
              "tokens_in": 0, "tokens_out": 0, "error": ""}
    start = time.perf_counter()
    try:
        response = openai_client().chat.completions.parse(
            model=model,
            messages=render(prompt, row),
            response_format=answer_schema(prompt),
            temperature=0,
            max_tokens=max_tokens,  # A runaway generation must not stall the run.
        )
        parsed = response.choices[0].message.parsed
        record.update(answer=parsed.answer, rationale=parsed.rationale, valid=True,
                      tokens_in=response.usage.prompt_tokens,
                      tokens_out=response.usage.completion_tokens)
    except Exception as error:
        record["error"] = type(error).__name__
    record["latency_s"] = time.perf_counter() - start
    return record


# Notebook 2: the runner and the judges

def pmap(fn, items, workers=8):
    """Run fn over items in parallel threads. Keeps input order. Shows progress."""
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(tqdm(pool.map(fn, items), total=len(items)))

def cached(path, build):
    """Runs cost money. Reuse the saved run when it exists. Delete the file to run again."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        build().reset_index().to_json(path, orient="records", lines=True)
    return pd.read_json(path, lines=True, dtype={"id": str}).set_index("id")

def config_key(prompt, model, split_name):
    """Name a run after everything that defines it. Edit the prompt and the key changes."""
    digest = hashlib.sha256(json.dumps(prompt, sort_keys=True).encode()).hexdigest()[:8]
    return f"{prompt['name']}_v{prompt['version']}_{digest}__{model}__{split_name}"

def run_config(prompt, model, split, split_name):
    """Run one config (prompt plus model) over a split. One row per question, scored."""
    def build():
        records = pmap(lambda row: answer_question(row, prompt, model), split.to_dict("records"))
        run = pd.DataFrame(records).set_index("id")
        if not run["valid"].any():
            raise RuntimeError(f"Every call failed: {run['error'].iloc[0]}")
        return run

    run = cached(RUNS / f"{config_key(prompt, model, split_name)}.jsonl", build)
    run = split.set_index("id").join(run)
    run["correct"] = (run["answer"] == run["gold"]).astype(int)
    return run

JUDGE_MODEL = "claude-sonnet-5" if os.environ.get("ANTHROPIC_API_KEY") else "gpt-4.1"
# A judge from a different model family limits self preference bias.

def extract_json(text):
    """Models sometimes wrap JSON in prose or code fences. Take the JSON part."""
    match = re.search(r"[\[{].*[\]}]", text, re.DOTALL)
    return match.group(0) if match else text

def ask_judge(system, user, model, attempts=2):
    """Ask the judge for a JSON verdict. Malformed JSON happens, so try twice before giving up."""
    for attempt in range(attempts):
        raw = call_model([{"role": "system", "content": system},
                          {"role": "user", "content": user}], model=model)
        try:
            return json.loads(extract_json(raw))
        except json.JSONDecodeError:
            if attempt == attempts - 1:
                raise

def judge_system(rubric):
    """Turn the rubric file into the judge's instructions."""
    lines = [
        "You grade the rationale a model wrote for a multiple choice question.",
        "You get the question, the correct answer, the model's answer and its rationale.",
        "Score each dimension from 1 to 5. Anchors describe scores 1, 3 and 5. Use 2 and 4 for in between.",
        "Grade the reasoning, not its length. A longer rationale is not a better one.",
        "",
    ]
    for name, spec in rubric["dimensions"].items():
        lines.append(f"{name}: {spec['definition']}")
        lines += [f"  {score} = {anchor}" for score, anchor in spec["anchors"].items()]
    keys = ", ".join(f'"{name}": <1-5>' for name in rubric["dimensions"])
    lines += ["", 'Reply with JSON only: {"reason": "<one or two sentences>", ' + keys + "}"]
    return "\n".join(lines)

def judge_rationale(row, rubric, model=JUDGE_MODEL):
    """Score one rationale on every rubric dimension. Reason first, scores second."""
    user = (f"Question:\n{format_question(row)}\n\nCorrect answer: {row['gold']}\n"
            f"Model answer: {row['answer']}\n\nRationale:\n{row['rationale']}")
    verdict = ask_judge(judge_system(rubric), user, model)
    scores = {name: int(verdict[name]) for name in rubric["dimensions"]}
    return {"id": row["id"], "reason": verdict.get("reason", ""), **scores}

def judge_run(run, rubric, key, model=JUDGE_MODEL):
    """Judge every rationale in a run. Cached under the run key and the rubric version."""
    rows = run.reset_index().to_dict("records")
    path = RUNS / f"judge_v{rubric['version']}__{key}.jsonl"
    return cached(path, lambda: pd.DataFrame(pmap(lambda row: judge_rationale(row, rubric, model), rows)).set_index("id"))


# Notebook 3: the statistics

def bootstrap_means(values, n_boot=10_000, seed=20261202):
    """Resample with replacement. Return the distribution of the mean."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    return values[idx].mean(axis=1)

def bootstrap_ci(values, level=0.95):
    tail = (1 - level) / 2
    return np.quantile(bootstrap_means(values), [tail, 1 - tail])

def sign_test(delta):
    """Exact sign test on paired differences. Ties carry no information.
    On 0/1 scores this is McNemar's exact test."""
    delta = np.asarray(delta)
    wins, losses = int((delta > 0).sum()), int((delta < 0).sum())
    p_value = binomtest(wins, wins + losses, 0.5).pvalue if wins + losses else 1.0
    return wins, losses, p_value

def holm(p_values):
    """Holm correction: the price of asking several questions of the same data."""
    p_values = pd.Series(p_values, dtype=float)
    ordered = p_values.sort_values()
    scaled = ordered * np.arange(len(ordered), 0, -1)
    return scaled.cummax().clip(upper=1.0).reindex(p_values.index)

def wilcoxon_test(delta):
    """Wilcoxon signed rank test on paired differences of ordinal scores."""
    delta = np.asarray(delta, dtype=float)
    return wilcoxon(delta).pvalue if np.any(delta != 0) else 1.0


# Notebook 4: cost

PRICE_PER_1M = {  # USD per million tokens. Prices move. Check your provider page before deciding.
    "gpt-4.1-mini": {"in": 0.40, "out": 1.60},
    "gpt-4o-mini": {"in": 0.15, "out": 0.60},
}

def cost_per_1k_questions(run, model):
    price = PRICE_PER_1M[model]
    per_question = (run["tokens_in"].mean() * price["in"]
                    + run["tokens_out"].mean() * price["out"]) / 1e6
    return 1000 * per_question
