"""How many distinct plane layouts the recipe's board generator makes, and how many of the held-out
boards' layouts also appear among the training boards. The placement function is copied from the
recipe's env.py (windmaple/planestrike-gemma4-rl@5d03937, initialize_random_hidden_board).
usage: python3 analysis/layouts.py
"""
import random

N = 6


def board(seed):
  rng = random.Random(seed)
  o = rng.randint(0, 3)
  if o == 0:
    r, c = rng.randint(1, N - 2), rng.randint(2, N - 2); tail = [(r, c - 2), (r - 1, c - 2), (r + 1, c - 2)]
  elif o == 1:
    r, c = rng.randint(1, N - 3), rng.randint(1, N - 3); tail = [(r + 2, c), (r + 2, c + 1), (r + 2, c - 1)]
  elif o == 2:
    r, c = rng.randint(1, N - 2), rng.randint(1, N - 3); tail = [(r, c + 2), (r - 1, c + 2), (r + 1, c + 2)]
  else:
    r, c = rng.randint(2, N - 2), rng.randint(1, N - 2); tail = [(r - 2, c), (r - 2, c + 1), (r - 2, c - 1)]
  return frozenset(tail + [(r, c), (r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)])


def main():
  possible = {board(s) for s in range(200_000)}
  train = {board(43_000_000 + i) for i in range(800)}   # E3a' training boards (100 steps x 8)
  held = [board(10_000_000 + i) for i in range(32)]     # E5 held-out boards
  print(f"distinct layouts the generator makes: {len(possible)}")
  print(f"distinct layouts among the 800 training boards: {len(train)}")
  print(f"held-out boards: 32, distinct layouts {len(set(held))}, of them also in training: {sum(h in train for h in set(held))}")


if __name__ == "__main__":
  main()
