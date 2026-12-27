"""Offline test of the controller with a SCRIPTED stand-in for the LLM (not a real model trace)."""
from react_agent import run_agent_loop

def scripted(replies):
    it = iter(replies)
    return lambda prompt: (next(it), {})

res = run_agent_loop("test", llm=scripted([
    'Action: reduce_features\nAction Input: {"dataset_name": "iris", "method": "pca", "n_components": 10}',
    'Action: reduce_features\nAction Input: {"dataset_name": "iris", "method": "pca", "n_components": }',
    'Action: train_sklearn_model\nAction Input: {"dataset": "iris"}',
    'Action: reduce_features\nAction Input: {"dataset_name": "iris", "method": "pca", "n_components": 2}',
    'Final Answer: done',
]))
assert [h["ok"] for h in res["history"]] == [False, False, True]
assert res["answer"] == "done"
print("PASS")
