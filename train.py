"""Train a Wordle agent with REINFORCE and compare it to a random-consistent baseline.

Policy: the board state goes through a small MLP to a 64-d vector; every word is
embedded from its letters; the score of a word is the dot product of the two.
Only words still consistent with the feedback can be played (action mask).

Run: python3 train.py            (about 10 minutes on a laptop CPU)
Out: model.pt, results.json
"""
import json
import time

import numpy as np
import torch
import torch.nn as nn

from wordle import MAX_GUESSES, Wordle, load_words

SEED, UPDATES, BATCH, LR, ENTROPY = 0, 400, 64, 1e-3, 0.01
FAIL_COST = MAX_GUESSES + 2  # reward = -guesses, or -FAIL_COST if not found

torch.manual_seed(SEED)
rng = np.random.default_rng(SEED)
words = load_words()
env = Wordle(words, rng)

# held-out targets: the agent never trains on these hidden words
perm = rng.permutation(len(words))
test_targets, train_targets = perm[: len(words) // 5], perm[len(words) // 5:]


class Policy(nn.Module):
    def __init__(self, word_ids):
        super().__init__()
        onehot = torch.zeros(len(word_ids), 130)
        onehot[torch.arange(len(word_ids)).repeat_interleave(5), (torch.arange(5) * 26).repeat(len(word_ids)) + torch.tensor(word_ids).ravel()] = 1
        self.register_buffer("word_feats", onehot)
        self.state_net = nn.Sequential(nn.Linear(Wordle.OBS_DIM, 256), nn.ReLU(), nn.Linear(256, 64))
        self.word_net = nn.Sequential(nn.Linear(130, 128), nn.ReLU(), nn.Linear(128, 64))

    def forward(self, obs, mask):
        logits = self.word_net(self.word_feats) @ self.state_net(obs)
        return logits.masked_fill(~mask, float("-inf"))


def play(policy, target, greedy=False):
    obs = env.reset(target)
    logps, ents = [], []
    while True:
        logits = policy(torch.from_numpy(obs), torch.from_numpy(env.candidates))
        dist = torch.distributions.Categorical(logits=logits)
        action = int(logits.argmax()) if greedy else int(dist.sample())
        logps.append(dist.log_prob(torch.tensor(action)))
        ents.append(dist.entropy())
        obs, won, done = env.step(action)
        if done:
            return won, env.turn, logps, ents


def evaluate(choose, targets):
    """choose(target) -> (won, guesses). Returns win rate and mean guesses (fails count as 7)."""
    res = [choose(t) for t in targets]
    wins = np.array([w for w, _ in res])
    guesses = np.array([g if w else MAX_GUESSES + 1 for w, g in res])
    return {"win_rate": round(float(wins.mean()), 4), "mean_guesses": round(float(guesses.mean()), 3)}


def random_consistent(target):
    env.reset(target)
    while True:
        _, won, done = env.step(rng.choice(np.flatnonzero(env.candidates)))
        if done:
            return won, env.turn


if __name__ == "__main__":
    policy = Policy(env.ids)
    opt = torch.optim.Adam(policy.parameters(), lr=LR)
    baseline, t0 = None, time.time()
    for update in range(1, UPDATES + 1):
        loss = 0.0
        rewards = []
        for target in rng.choice(train_targets, BATCH):
            won, n, logps, ents = play(policy, target)
            r = -n if won else -FAIL_COST
            rewards.append(r)
            adv = r - (baseline if baseline is not None else r)
            loss = loss - adv * torch.stack(logps).sum() - ENTROPY * torch.stack(ents).sum()
        opt.zero_grad()
        (loss / BATCH).backward()
        opt.step()
        m = float(np.mean(rewards))
        baseline = m if baseline is None else 0.9 * baseline + 0.1 * m
        if update % 20 == 0:
            print(f"update {update:4d}  mean reward {m:6.2f}  baseline {baseline:6.2f}  {time.time() - t0:5.0f}s", flush=True)

    torch.save(policy.state_dict(), "model.pt")
    with torch.no_grad():
        results = {
            "words": len(words),
            "test_targets": len(test_targets),
            "random_consistent": evaluate(random_consistent, test_targets),
            "rl_agent_greedy": evaluate(lambda t: play(policy, t, greedy=True)[:2], test_targets),
        }
    print(json.dumps(results, indent=2))
    with open("results.json", "w") as f:
        json.dump(results, f, indent=2)
