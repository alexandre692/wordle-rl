"""Wordle environment for reinforcement learning.

The agent picks a word index; the env answers with a colour pattern
(0 = grey, 1 = yellow, 2 = green per letter) and keeps the set of words
still consistent with every answer so far (used as the action mask).
"""
import numpy as np

WORD_LEN, MAX_GUESSES = 5, 6


def load_words(path="/usr/share/dict/words"):
    with open(path) as f:
        words = sorted({w.strip() for w in f if len(w.strip()) == WORD_LEN and w.strip().isalpha() and w.strip().islower()})
    return words


def encode(words):
    """(N, 5) array of letter ids 0..25."""
    return np.array([[ord(c) - 97 for c in w] for w in words], dtype=np.int64)


def patterns(guess, targets):
    """Colour pattern of one guess (5,) against many targets (M, 5), as base-3 ints (M,).

    Handles repeated letters like the real game: a letter is yellow only while the
    target still has unmatched copies of it.
    """
    green = targets == guess
    counts = np.zeros((len(targets), 26), dtype=np.int64)
    rows = np.arange(len(targets))
    for i in range(WORD_LEN):
        np.add.at(counts, (rows[~green[:, i]], targets[~green[:, i], i]), 1)
    colour = green.astype(np.int64) * 2
    for i in range(WORD_LEN):
        yellow = ~green[:, i] & (counts[:, guess[i]] > 0)
        colour[yellow, i] = 1
        counts[yellow, guess[i]] -= 1
    return colour @ (3 ** np.arange(WORD_LEN))


def decode_pattern(code):
    return [(code // 3**i) % 3 for i in range(WORD_LEN)]


class Wordle:
    """Observation (318 floats):
    green[pos, letter] (130) | not_here[pos, letter] (130) | present[letter] (26) | absent[letter] (26) | turn one-hot (6)
    """
    OBS_DIM = 130 + 130 + 26 + 26 + MAX_GUESSES

    def __init__(self, words, rng=None):
        self.words = words
        self.ids = encode(words)
        self.rng = rng or np.random.default_rng()

    def reset(self, target=None):
        self.target = self.rng.integers(len(self.words)) if target is None else target
        self.candidates = np.ones(len(self.words), dtype=bool)
        self.green = np.zeros((WORD_LEN, 26))
        self.not_here = np.zeros((WORD_LEN, 26))
        self.present = np.zeros(26)
        self.absent = np.zeros(26)
        self.turn = 0
        return self.obs()

    def obs(self):
        turn = np.zeros(MAX_GUESSES)
        turn[min(self.turn, MAX_GUESSES - 1)] = 1
        return np.concatenate([self.green.ravel(), self.not_here.ravel(), self.present, self.absent, turn]).astype(np.float32)

    def step(self, action):
        guess = self.ids[action]
        code = patterns(guess, self.ids[[self.target]])[0]
        colours = decode_pattern(code)
        for i, (letter, c) in enumerate(zip(guess, colours)):
            if c == 2:
                self.green[i, letter] = 1
                self.present[letter] = 1
            elif c == 1:
                self.not_here[i, letter] = 1
                self.present[letter] = 1
            else:
                self.not_here[i, letter] = 1
                if not self.present[letter]:
                    self.absent[letter] = 1
        idx = np.flatnonzero(self.candidates)
        self.candidates[idx[patterns(guess, self.ids[idx]) != code]] = False
        self.turn += 1
        won = action == self.target
        done = won or self.turn >= MAX_GUESSES
        return self.obs(), won, done


if __name__ == "__main__":
    # self-check of the colour rules, including repeated letters
    def pat(g, t):
        return decode_pattern(patterns(encode([g])[0], encode([t]))[0])
    assert pat("crane", "crane") == [2, 2, 2, 2, 2]
    assert pat("speed", "abide") == [0, 0, 1, 0, 1]      # abide has one e: only the first e is yellow
    assert pat("speed", "erase") == [1, 0, 1, 1, 0]      # erase has two e: both e are yellow
    assert pat("eerie", "where") == [1, 0, 1, 0, 2]      # last e green, so only the first e is yellow
    words = load_words()
    env = Wordle(words, np.random.default_rng(0))
    env.reset(target=words.index("crane"))
    _, won, done = env.step(words.index("crane"))
    assert won and done and env.candidates.sum() == 1
    print(f"ok — {len(words)} words")
