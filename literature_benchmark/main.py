import sys
import time
from collections import Counter
from wordle import *

# Calculate the average score obtained by the entropy-greedy algorithm through all answers
#
#   python main.py orig            # 12972 guesses / 2315 answers (Bertsimas & Paskov: optimal 3.421)
#   python main.py nyt             # 12972 guesses / 2309 answers (Selby: optimal 3.4201)
#   python main.py mine            # your lists in ../ (12947 / 2309)
#   add --old-rule to score like ../main.py: the game only ends once one answer is left
#   (a lucky correct guess is not counted as a win) and the last answer is skipped
#   add --verbose to print every game


def play(patterns: np.ndarray, answer: int, answer_to_word: np.ndarray,
         best_guesses: dict, old_rule: bool) -> list[int]:
    """Play one game with the entropy-greedy strategy, return the guesses made (indices in valid_words)"""
    state = np.arange(patterns.shape[1])
    guesses = []

    while True:
        if len(state) == 1:
            guesses.append(int(answer_to_word[state[0]]))  # the only possible answer, as in ../main.py
            return guesses

        key = state.tobytes()
        if key not in best_guesses:        # the strategy is deterministic: one entropy scan per state
            best_guesses[key] = find_best_guess(patterns, state)
        guess = best_guesses[key]
        guesses.append(guess)

        color = int(patterns[guess, answer])
        if color == 242 and not old_rule:  # (2,2,2,2,2): guessed the answer
            return guesses
        state = reduce_possibilities(patterns, guess, color, state)


if __name__ == '__main__':
    args = sys.argv[1:]
    name = args[0] if args and not args[0].startswith("--") else "nyt"
    old_rule = "--old-rule" in args
    verbose = "--verbose" in args
    boxes = ["⬜️", "🟨", "🟩️"]

    words_file, answers_file = WORD_LISTS[name]
    valid_words = load_wordlist(words_file)
    valid_answers0 = load_wordlist(answers_file)
    word_index = {word: i for i, word in enumerate(valid_words)}
    answer_to_word = np.array([word_index[a] for a in valid_answers0])   # answers must be valid guesses
    patterns = load_patterns(name, valid_words, valid_answers0)
    print(f"Word lists '{name}': {len(valid_words)} guesses, {len(valid_answers0)} answers"
          + (" (old scoring rule)" if old_rule else ""))

    start = time.perf_counter()
    best_guesses = {}
    freq = []
    games = range(len(valid_answers0) - 1) if old_rule else range(len(valid_answers0))

    for i in games:
        guesses = play(patterns, i, answer_to_word, best_guesses, old_rule)
        freq.append(len(guesses))
        if verbose:
            print(f"--------- Game {i + 1}: {valid_answers0[i]} ---------")
            for g in guesses:
                color = compare(valid_words[g], valid_answers0[i])
                print(f"Guessing: {valid_words[g]} {''.join(boxes[c] for c in color)}")
            print(f"Score: {len(guesses)}")

    first = valid_words[best_guesses[np.arange(len(valid_answers0)).tobytes()]]
    print(f"First guess: {first}")
    print(f"Scores: {dict(sorted(Counter(freq).items()))}")
    print(f"Worst case: {max(freq)}")
    print(f"Average score: {sum(freq) / len(valid_answers0):.4f}")
    print(f"Time: {time.perf_counter() - start:.1f}s")
