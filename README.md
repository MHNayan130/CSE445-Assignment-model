# CSE 445 Assignment 3

## Setup (Windows PowerShell, then Ubuntu)
    wsl --install -d Ubuntu-22.04
    python3 -m venv venv && source venv/bin/activate
    pip install -r requirements.txt
    curl -fsSL https://ollama.com/install.sh | sh
    ollama serve &
    ollama pull llama3.2:3b

## Run
    python q_learning.py                  # Problem 1
    python benchmark_runner.py --direct   # tools only, no LLM
    python benchmark_runner.py            # agent traces + latency, saved in logs/
    python react_agent.py "your task"
