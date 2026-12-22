import sys
import pandas as pd

from evaluation import evaluate, load_split

first, second = sys.argv[1], sys.argv[2]
test = load_split("test")
a = pd.read_csv(f"results/{first}_probabilities.csv")
b = pd.read_csv(f"results/{second}_probabilities.csv")[a.columns]
assert len(a) == len(b) == len(test), "Both models must be tested on the same tickets"

average = (a + b) / 2
predicted = average.idxmax(axis=1)
evaluate("ensemble", test, predicted, average.to_numpy(), list(average.columns))