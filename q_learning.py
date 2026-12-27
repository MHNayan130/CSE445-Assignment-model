"""Problem 1(d): tabular Q-learning on a 2x2 GridWorld."""
import numpy as np

STATES = [(0, 0), (0, 1), (1, 0), (1, 1)]
ACTIONS = ["UP", "DOWN", "LEFT", "RIGHT"]
# State = (horizontal, vertical), matching the grid drawn in the assignment.
MOVES = {"UP": (0, 1), "DOWN": (0, -1), "LEFT": (-1, 0), "RIGHT": (1, 0)}
START, GOAL = (0, 0), (1, 1)
ALPHA, GAMMA, EPISODES = 0.1, 0.9, 500
EPS_START, EPS_MIN, EPS_DECAY = 1.0, 0.1, 0.995


def step(state, action):
    x = min(max(state[0] + MOVES[action][0], 0), 1)
    y = min(max(state[1] + MOVES[action][1], 0), 1)
    nxt = (x, y)
    done = nxt == GOAL
    return nxt, (1.0 if done else 0.0), done


def choose(q_row, eps, rng):
    if rng.random() < eps:
        return int(rng.integers(len(ACTIONS)))
    best = np.flatnonzero(q_row == q_row.max())  # random tie-break
    return int(rng.choice(best))


def train(seed=42, episodes=EPISODES, eps_min=EPS_MIN):
    rng = np.random.default_rng(seed)
    Q = np.zeros((len(STATES), len(ACTIONS)))
    steps_log, eps = [], EPS_START
    for _ in range(episodes):
        state, done, steps = START, False, 0
        while not done and steps < 100:
            s = STATES.index(state)
            a = choose(Q[s], eps, rng)
            nxt, r, done = step(state, ACTIONS[a])
            target = r if done else r + GAMMA * Q[STATES.index(nxt)].max()
            Q[s, a] += ALPHA * (target - Q[s, a])
            state, steps = nxt, steps + 1
        steps_log.append(steps)
        eps = max(eps_min, eps * EPS_DECAY)
    return Q, steps_log


if __name__ == "__main__":
    Q, steps = train()
    print("Final Q-table")
    print(f"{'state':8}" + "".join(f"{a:>9}" for a in ACTIONS))
    for s, row in zip(STATES, Q):
        print(f"{str(s):8}" + "".join(f"{v:9.4f}" for v in row))
    for lo in range(0, EPISODES, 100):
        print(f"episodes {lo+1:3}-{lo+100}: mean steps = {np.mean(steps[lo:lo+100]):.2f}")
    for s in STATES[:3]:
        row = Q[STATES.index(s)]
        best = [a for a, v in zip(ACTIONS, row) if row.max() - v < 0.01]
        print(f"pi*{s} = {' or '.join(best)}   V = {row.max():.4f}")

    # Supplementary check (not the required run): pure exploration, longer training.
    Q_long, _ = train(episodes=5000, eps_min=1.0)
    print("Q after 5000 episodes with epsilon = 1")
    print(np.round(Q_long[:3], 4))
