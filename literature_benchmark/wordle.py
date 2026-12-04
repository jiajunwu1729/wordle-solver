import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

# name -> (guess list, answer list), relative to this folder
WORD_LISTS = {
    "orig": ("lists/wordlist_orig_all.txt", "lists/wordlist_orig_hidden.txt"),                 # 12972 / 2315
    "nyt": ("lists/wordlist_nyt20220316_all.txt", "lists/wordlist_nyt20220316_hidden.txt"),    # 12972 / 2309
    "mine": ("../valid-wordle-words.txt", "../valid-wordle-answers.txt"),                       # 12947 / 2309
}


def load_wordlist(filepath: str) -> list[str]:
    """Load words from file, convert to uppercase"""
    with open(os.path.join(HERE, filepath), "r") as f:
        return [line.strip().upper() for line in f if line.strip()]


def compare(guess: str, answer: str) -> list[int]:
    """Return Wordle coloring as list of 5 values: 0=grey, 1=yellow, 2=green"""
    result = [0] * 5
    guess = list(guess)
    answer = list(answer)

    # Green
    for i in range(5):
        if guess[i] == answer[i]:
            result[i] = 2
            guess[i] = '#'
            answer[i] = '$'

    # Yellow
    for i in range(5):
        for j in range(5):
            if guess[i] == answer[j]:
                result[i] = 1
                answer[j] = '$'
                break

    return result


def ternary(color: list[int]) -> int:
    """Convert each wordle coloring to a unique number by ternary"""
    return sum([color[i] * 3**(4 - i) for i in range(5)])


def build_patterns(valid_words: list[str], valid_answers: list[str]) -> np.ndarray:
    """patterns[g, a] = ternary(compare(valid_words[g], valid_answers[a])), computed with numpy"""
    W = np.array([[ord(c) - 65 for c in w] for w in valid_words], np.int8)
    A = np.array([[ord(c) - 65 for c in w] for w in valid_answers], np.int8)
    patterns = np.zeros((len(W), len(A)), np.uint8)
    powers = np.array([81, 27, 9, 3, 1], np.uint8)
    onehot = np.eye(26, dtype=np.int8)[A]                       # (answers, 5, 26)

    for g in range(len(W)):
        green = A == W[g]
        letters_left = (onehot * (~green)[:, :, None]).sum(1)  # letters of each answer not matched green
        color = green.astype(np.uint8) * 2
        for i in range(5):
            yellow = (~green[:, i]) & (letters_left[:, W[g, i]] > 0)
            color[yellow, i] = 1
            letters_left[yellow, W[g, i]] -= 1
        patterns[g] = color @ powers
    return patterns


def load_patterns(name: str, valid_words: list[str], valid_answers: list[str]) -> np.ndarray:
    """Load the compare() cache of a word list, build and check it if missing"""
    path = os.path.join(HERE, "lists", f"patterns_{name}.npz")
    if os.path.exists(path):
        cache = np.load(path)
        if list(cache["words"]) == valid_words and list(cache["answers"]) == valid_answers:
            return cache["patterns"]

    print(f"Building compare cache for '{name}'...")
    patterns = build_patterns(valid_words, valid_answers)

    # spot check against the plain compare()
    rng = np.random.default_rng(0)
    for _ in range(20000):
        g, a = rng.integers(len(valid_words)), rng.integers(len(valid_answers))
        assert patterns[g, a] == ternary(compare(valid_words[g], valid_answers[a]))

    np.savez(path, patterns=patterns, words=np.array(valid_words), answers=np.array(valid_answers))
    return patterns


def calculate_entropies(patterns: np.ndarray, state: np.ndarray) -> np.ndarray:
    """Entropy of every guess at once, given the remaining possible answers (indices in state)"""
    n_words = patterns.shape[0]
    p = patterns[:, state].astype(np.int64) + np.arange(n_words)[:, None] * 243
    counts = np.bincount(p.ravel(), minlength=n_words * 243).reshape(n_words, 243)

    # sort each row so that guesses with the same split get bit-identical entropies (fair ties)
    counts = -np.sort(-counts, axis=1)
    probs = counts / len(state)
    with np.errstate(divide="ignore", invalid="ignore"):
        info = np.where(probs == 0, 0, probs * np.log2(1 / probs))
    return info.sum(axis=1)


def find_best_guess(patterns: np.ndarray, state: np.ndarray) -> int:
    """Index of the guess with maximal entropy (first one in the guess list on ties)"""
    return int(np.argmax(calculate_entropies(patterns, state)))


def reduce_possibilities(patterns: np.ndarray, guess: int, color: int, state: np.ndarray) -> np.ndarray:
    """Filter the possible answers"""
    return state[patterns[guess, state] == color]
