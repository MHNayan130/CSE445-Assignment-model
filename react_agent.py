"""Local ReAct agent (Ollama) with self-healing tool calls and latency logging."""
import inspect
import json
import math
import re
import sys
import time

import requests

from ml_tools import AVAILABLE_TOOLS

OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
MODEL_NAME = "llama3.2:3b"
MAX_RETRIES = 3

SYSTEM_PROMPT = """You are an Autonomous Machine Learning Assistant.
Datasets: iris, wine, breast_cancer.
Tools:
1. load_dataset_summary(dataset_name)
2. train_sklearn_model(dataset_name, model_type, test_size=0.2)
   model_type: decision_tree, logistic_regression, random_forest, svm
3. tune_hyperparameters(dataset_name, model_type)   model_type: svm, decision_tree
4. reduce_features(dataset_name, method, n_components)   method: pca, sfs
5. train_pytorch_mlp(dataset_name, hidden_dim=32, epochs=50, lr=0.01, dropout=0.2, scheduler="cosine")
6. cross_validate_model(dataset_name, model_type)
A PyTorch MLP is trained ONLY with train_pytorch_mlp, never with train_sklearn_model.

Call ONE tool at a time in exactly this format, then stop:
Thought: your reasoning
Action: tool_name
Action Input: {"param_name": "value"}

If an Observation contains "error", read the hint and call again with corrected arguments.
Never invent numbers. When you have all observations, reply:
Thought: I have gathered all necessary experimental data.
Final Answer: your analysis
"""


def query_local_llm(messages):
    payload = {"model": MODEL_NAME, "messages": messages, "stream": False,
               "options": {"temperature": 0.1, "stop": ["Observation:"], "num_ctx": 8192}}
    start = time.perf_counter()
    r = requests.post(OLLAMA_URL, json=payload, timeout=600)
    if r.status_code != 200:
        raise RuntimeError(f"Ollama error: {r.text}")
    j = r.json()
    stats = {"wall_s": round(time.perf_counter() - start, 2),
             "load_s": round(j.get("load_duration", 0) / 1e9, 2),
             "prompt_tokens": j.get("prompt_eval_count", 0),
             "output_tokens": j.get("eval_count", 0),
             "tokens_per_s": round(j.get("eval_count", 0) / max(j.get("eval_duration", 0) / 1e9, 1e-9), 1)}
    return j["message"]["content"], stats


def parse_action(text):
    """Return (tool, kwargs) or None. raw_decode handles nested braces."""
    name = re.search(r"^\s*Action:\s*`?([A-Za-z0-9_]+)", text, re.M)
    start = re.search(r"Action Input:\s*(?:```(?:json)?\s*)?(?=\{)", text)
    if not name:
        return None
    if not start:
        raise ValueError("Missing 'Action Input: {...}' JSON object.")
    kwargs, _ = json.JSONDecoder().raw_decode(text[start.end():])
    return name.group(1), kwargs


def execute(tool, kwargs):
    """Run a tool. Returns (ok, observation_json)."""
    def fail(msg, hint):
        return False, json.dumps({"error": msg, "hint": hint})
    if tool not in AVAILABLE_TOOLS:
        return fail(f"Tool '{tool}' not recognized.", f"Use one of {list(AVAILABLE_TOOLS)}.")
    func = AVAILABLE_TOOLS[tool]
    sig = str(inspect.signature(func))
    try:
        inspect.signature(func).bind(**kwargs)
    except TypeError as e:
        return fail(str(e), f"Signature is {tool}{sig}.")
    try:
        result = func(**kwargs)
    except Exception as e:  # shape mismatch, bad value, NaN loss, ...
        return fail(f"{type(e).__name__}: {e}", getattr(e, "hint", f"Check arguments: {tool}{sig}."))
    if any(isinstance(v, float) and not math.isfinite(v) for v in json.loads(result).values()):
        return fail("Non-finite metric.", "Lower lr or change the model.")
    return True, result


def numbers_in(obj):
    if isinstance(obj, dict):
        return [n for v in obj.values() for n in numbers_in(v)]
    if isinstance(obj, list):
        return [n for v in obj for n in numbers_in(v)]
    return [float(obj)] if isinstance(obj, (int, float)) else []


def unsupported_numbers(answer, history):
    """Decimals in the answer that match no tool output (catches invented metrics)."""
    seen = [n for h in history if h["ok"] for n in numbers_in([h["result"], h["args"]])]
    bad = []
    for text in re.findall(r"\d+\.\d+", answer):
        tol = 0.5 * 10 ** -len(text.split(".")[1]) + 1e-9
        v = float(text)
        if not any(abs(v - n) <= tol or abs(v - 100 * n) <= tol for n in seen):
            bad.append(text)
    return bad


def missing_calls(required, history):
    """Required (tool, args) pairs that have no successful call yet."""
    def done(tool, args):
        return any(h["ok"] and h["tool"] == tool and
                   all(h["args"].get(k) == v for k, v in args.items()) for h in history)
    return [(t, a) for t, a in required if not done(t, a)]


def observe(messages, reply, observation):
    """Record the model's turn (if any) and the controller's answer as separate chat turns."""
    if reply:
        messages.append({"role": "assistant", "content": reply.strip()})
    messages.append({"role": "user", "content": f"Observation: {observation}"})


def run_agent_loop(user_query, max_iterations=16, llm=query_local_llm, required=()):
    messages = [{"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"User Query: {user_query}"}]
    history, latency, failures, answer = [], [], {}, None
    for step in range(1, max_iterations + 1):
        print(f"\n--- Step {step} ---")
        out, stats = llm(messages)
        latency.append(stats)
        print(out.strip(), f"\n[latency] {stats}")
        try:
            action = parse_action(out)
        except ValueError as e:  # includes JSONDecodeError
            obs = json.dumps({"error": f"Could not parse action: {e}",
                              "hint": "Send one valid JSON object with double quotes."})
            observe(messages, out, obs)
            print("Observation:", obs)
            continue
        if action:  # run actions first: ignore any answer guessed in the same turn
            out = out.split("Final Answer:")[0]
            tool, kwargs = action
            if any(h["tool"] == tool and h["args"] == kwargs for h in history):
                todo = missing_calls(required, history)
                if todo:
                    msg = (f"Not run: you already made this exact call. Do something different. Next reply with\n"
                           f"Action: {todo[0][0]}\nAction Input: {json.dumps(todo[0][1])}\n"
                           "If that call failed before, change the argument as its hint says.")
                else:
                    msg = "Not run: you already made this exact call. Write the Final Answer now."
                print("Controller:", msg)
                observe(messages, out, msg)
                continue
            ok, obs = execute(tool, kwargs)
            history.append({"tool": tool, "args": kwargs, "ok": ok, "result": json.loads(obs)})
            print("Observation:", obs)
            observe(messages, out, obs)
            if not ok:
                failures[tool] = failures.get(tool, 0) + 1
                if failures[tool] >= MAX_RETRIES:
                    observe(messages, None, f"{tool} failed {MAX_RETRIES} times. Do not call it again.")
        elif "Final Answer:" in out and any(h["ok"] for h in history):
            text = out.split("Final Answer:", 1)[1].strip()
            todo, bad = missing_calls(required, history), unsupported_numbers(text, history)
            if not todo and not bad:
                answer = text
                print("\n>>> Task completed.")
                break
            if todo:  # drop the rejected text so the model does not copy it
                tool, args = todo[0]
                msg = (f"Answer rejected: {len(todo)} required call(s) missing. Next reply with\n"
                       f"Action: {tool}\nAction Input: {json.dumps(args)}")
            else:
                msg = (f"Answer rejected: these numbers are in no tool output: {bad}. "
                       "Rewrite the Final Answer using only numbers from the Observations.")
            print("Controller:", msg)
            observe(messages, None, msg)
        else:
            observe(messages, out, "Call a tool with Action and Action Input first.")
    if answer is None:
        print("\n>>> Task FAILED: no verified answer within the step limit.")
    return {"answer": answer, "history": history, "latency": latency}


if __name__ == "__main__":
    task = " ".join(sys.argv[1:]) or (
        "Analyze the breast_cancer dataset, train a random_forest and a PyTorch MLP on it, "
        "compare their accuracies, and recommend the best model for clinical screening.")
    run_agent_loop(task)
