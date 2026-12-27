"""Benchmark: 3 algorithms x 2 datasets with 5-fold CV.
  python benchmark_runner.py           agent run (needs Ollama), saves logs/
  python benchmark_runner.py --direct  same tools without the LLM
"""
import contextlib
import json
import sys
from pathlib import Path

import numpy as np

from ml_tools import cross_validate_model
from react_agent import run_agent_loop

MODELS = ["logistic_regression", "svm", "random_forest"]
DATA = ["breast_cancer", "wine"]

BENCHMARK = ("Use cross_validate_model to evaluate logistic_regression, svm and random_forest "
             "on breast_cancer and on wine (6 calls, one per step). Then give a Markdown table "
             "with columns Dataset, Model, CV mean, CV std, and discuss variance and trade-offs.")
TRACES = {
    "trace1_clinical": "Analyze breast_cancer, train a random_forest and a PyTorch MLP, compare "
                       "them and recommend one for clinical screening.",
    "trace2_tuning_pca": "On wine, tune an svm, then apply pca with 5 components and compare.",
    "trace3_self_healing": "On iris, call reduce_features with method pca and n_components 10 "
                           "first. If it fails, correct the argument and retry.",
    "benchmark": BENCHMARK,
}

# Calls each task must complete before the controller accepts a Final Answer.
REQUIRED = {
    "trace1_clinical": [
        ("train_sklearn_model", {"dataset_name": "breast_cancer", "model_type": "random_forest"}),
        ("train_pytorch_mlp", {"dataset_name": "breast_cancer"})],
    "trace2_tuning_pca": [
        ("tune_hyperparameters", {"dataset_name": "wine", "model_type": "svm"}),
        ("reduce_features", {"dataset_name": "wine", "method": "pca", "n_components": 5})],
    "trace3_self_healing": [("reduce_features", {"dataset_name": "iris", "method": "pca"})],
    "benchmark": [("cross_validate_model", {"dataset_name": d, "model_type": m})
                  for d in DATA for m in MODELS],
}


def table(rows):
    lines = ["| Dataset | Model | CV mean | CV std |", "|---|---|---|---|"]
    lines += [f"| {r['dataset']} | {r['model']} | {r['cv_mean_accuracy']:.4f} | {r['cv_std']:.4f} |"
              for r in rows]
    return "\n".join(lines)


class Tee:
    def __init__(self, *files):
        self.files = files

    def write(self, s):
        for f in self.files:
            f.write(s)

    def flush(self):
        for f in self.files:
            f.flush()


def main():
    Path("logs").mkdir(exist_ok=True)
    if "--direct" in sys.argv:
        rows = [json.loads(cross_validate_model(d, m)) for d in DATA for m in MODELS]
        Path("logs/direct_table.md").write_text(table(rows))
        print(table(rows))
        return
    latency = []
    for name, query in TRACES.items():
        with open(f"logs/{name}.log", "w") as f, contextlib.redirect_stdout(Tee(sys.stdout, f)):
            res = run_agent_loop(query, required=REQUIRED[name])
        latency += res["latency"]
        if name == "benchmark":
            rows = [h["result"] for h in res["history"]
                    if h["ok"] and h["tool"] == "cross_validate_model"]
            Path("logs/benchmark_table.md").write_text(table(rows))
    summary = {"calls": len(latency)}
    for key in ("wall_s", "tokens_per_s", "prompt_tokens", "output_tokens"):
        values = [x[key] for x in latency]
        summary[key] = {"median": float(np.median(values)), "max": float(max(values))}
    summary["first_load_s"] = latency[0]["load_s"]
    Path("logs/latency.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
