# CSE 445 Assignment 3: Q-Learning and a Local LLM ML Agent

## What this project does

1. **Q-learning (Problem 1):** an agent learns the shortest path to the goal in a 2×2 GridWorld.
2. **Local ML agent (Problem 2):** a language model (`llama3.2:3b`, served by Ollama) reads a task in plain English, chooses Python tools, reads their results and writes an answer. It runs fully on your own computer, with no paid API.

The agent can summarize datasets (Iris, Wine, Breast Cancer), train Scikit-Learn and PyTorch models, tune SVM and decision tree settings, reduce features (PCA or sequential selection) and run cross-validation. When a tool call fails, the error and a hint are sent back to the model so it can retry.

## Project files

| File | Purpose |
| --- | --- |
| `q_learning.py` | Problem 1: trains the agent and prints the Q-table and policy |
| `ml_tools.py` | The machine learning tools |
| `react_agent.py` | The ReAct loop, error recovery and answer checks |
| `benchmark_runner.py` | Runs four agent tasks and records latency |
| `test_agent.py` | Tests the controller with scripted replies (no LLM needed) |
| `requirements.txt` | Python libraries |
| `logs/` | Execution logs and latency results |

## Requirements

- Windows 10 or 11 with WSL2 (Ubuntu 22.04)
- About 8 GB RAM and a few GB of free disk space
- Internet connection for the first setup
- A GPU is optional. It was tested on CPU only (Intel i7-1185G7)

## Installation (first time only)

**1.** In Windows PowerShell (as Administrator), install Ubuntu, then restart if asked:

```bash
wsl --install -d Ubuntu-22.04
```

**2.** Open **Ubuntu 22.04** from the Start menu. Run all remaining commands there.

```bash
sudo apt update
sudo apt install -y git python3-venv python3-pip curl zstd
```

**3.** Download the project:

```bash
cd ~
git clone https://github.com/MHNayan130/CSE445-Assignment-model.git
cd CSE445-Assignment-model
```

**4.** Create a virtual environment and install the libraries:

```bash
python3 -m venv venv
source venv/bin/activate
# No NVIDIA GPU? Run the next line first (smaller download)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

**5.** Install Ollama and download the model (about 2 GB):

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull llama3.2:3b
```

## How to run

Each time you open a new terminal, start with:

```bash
cd ~/CSE445-Assignment-model
source venv/bin/activate
```

| What you want | Command |
| --- | --- |
| Q-learning results | `python q_learning.py` |
| Full agent benchmark | `python benchmark_runner.py` |
| Your own task | `python react_agent.py "Tune an svm on the wine dataset"` |
| Benchmark table without the LLM | `python benchmark_runner.py --direct` |
| Controller test | `python test_agent.py` |

## Where the output is

The full benchmark saves these files in `logs/`:

- `trace1_clinical.log`, `trace2_tuning_pca.log`, `trace3_self_healing.log`, `benchmark.log`: the agent's steps
- `benchmark_table.md`: cross-validation results table
- `latency.json`: response time and token speed

To open the folder in Windows:

```bash
explorer.exe logs
```

## Important notes

- **Back up the logs before rerunning**, because a new run overwrites them: `cp -r logs logs_backup`
- **Check the model's conclusions.** A small model can misread correct results. Trust the `Observation:` lines in the logs over its written summary.
- **Results can differ between runs**, and some tasks may end with `Task FAILED`.
- **Speed:** the first reply is slow while the model loads. On the test laptop a typical call took about 11 seconds.
- **Not for medical use.** The breast cancer experiment is a learning exercise only.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `Connection refused` on port 11434 | Run `ollama serve > ollama.log 2>&1 &`, wait a few seconds and retry |
| `model not found` | Run `ollama pull llama3.2:3b` |
| `ModuleNotFoundError` | Run `source venv/bin/activate`, then `pip install -r requirements.txt` |
| `requirements.txt` not found | Run `cd ~/CSE445-Assignment-model` |

## Acknowledgement

References: Raschka, Liu and Mirjalili, *Machine Learning with PyTorch and Scikit-Learn* (2022); Yao et al., *ReAct* (ICLR 2023).
