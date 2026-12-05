# Wordle RL

A Wordle environment and an agent trained with reinforcement learning (REINFORCE), from scratch in NumPy + PyTorch.

- `wordle.py` — the game: real colour rules (including repeated letters), a 318-feature board state, and the set of words still consistent with the feedback (used as the action mask). `python3 wordle.py` runs its self-check.
- `train.py` — policy network (board state MLP · letter-based word embeddings → one score per word), REINFORCE with a moving-average baseline and an entropy bonus. `python3 train.py` trains in ~8 minutes on a laptop CPU and writes `model.pt` and `results.json`.

## Results

8,506 English five-letter words; 20% of them held out as hidden words the agent never trains on. Evaluated on those 1,701 words:

| Agent | Solved in ≤ 6 guesses | Mean guesses (fail = 7) |
|---|---|---|
| Random guess among still-possible words | 92.4% | 4.71 |
| RL agent (greedy) | **97.0%** | **4.34** |
