import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from evaluation import load_split

tickets = pd.concat([load_split(name) for name in ["train", "validation", "test"]],
                    ignore_index=True)
vectors = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit_transform(tickets["text"])

# For each ticket, find the most similar other ticket (its "twin")
twin, similarity = [], []
for start in range(0, vectors.shape[0], 200):
    scores = (vectors[start:start + 200] @ vectors.T).toarray()
    for row in range(len(scores)):
        scores[row, start + row] = 0  # ignore the ticket itself
    twin.extend(scores.argmax(axis=1))
    similarity.extend(scores.max(axis=1))

tickets["twin_department"] = tickets["department"].to_numpy()[twin]
tickets["twin_text"] = tickets["text"].to_numpy()[twin]
tickets["similarity"] = similarity

for threshold in [0.5, 0.7, 0.9]:
    close = tickets[tickets["similarity"] >= threshold]
    if len(close):
        same = (close["department"] == close["twin_department"]).mean()
        print(f"Similarity >= {threshold}: {len(close)} tickets, "
              f"twin has the same department: {same:.1%}")

# Save very similar tickets with different departments
conflicts = tickets[(tickets["similarity"] >= 0.7)
                    & (tickets["department"] != tickets["twin_department"])]
conflicts[["text", "department", "twin_text", "twin_department", "similarity"]].to_csv(
    "results/label_conflicts.csv", index=False)
print(f"{len(conflicts)} conflicts saved to results/label_conflicts.csv")