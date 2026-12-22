import json
import sqlite3 
from pathlib import Path 
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score, top_k_accuracy_score)

def load_split(name):
    """
    Load tickets for a given dataset split from the sql database.
    Input:
        split name (e.g. 'train', 'validation', 'test')
    Output:
        pandas table
    """
    connection = sqlite3.connect("data/tickets.db")
    table = pd.read_sql("""
        SELECT ticket.text, ticket.language, department.name AS department
        FROM ticket
        JOIN department ON department.id = ticket.department_id
        WHERE ticket.split = ?
        ORDER BY ticket.id
    """, connection, params=(name,))
    connection.close()
    return table

def evaluate(name, test, predicted, probabilities=None, labels=None):
    """
    Evaluate model predictions, save probabilities, and write metrics, confusion matrix, and errors.
    Input:
        name: model name
        test table
        predicted labels 
        probabilities 
        class labels
    Output:
        None
    """
    folder = Path("results")
    folder.mkdir(exist_ok=True)
    correct = test["department"]
    predicted = pd.Series(list(predicted), index=test.index)

    # Main scores, overall and per language
    scores = {
        "model": name,
        "accuracy": round(accuracy_score(correct, predicted), 3),
        "macro_f1": round(f1_score(correct, predicted, average="macro"), 3),
    }
    for language in ["de", "en"]:
        rows = test["language"] == language
        scores[f"macro_f1_{language}"] = round(
            f1_score(correct[rows], predicted[rows], average="macro"), 3)

    # Is the right department among the three best suggestions
    if probabilities is not None:
        scores["top3_accuracy"] = round(
            top_k_accuracy_score(correct, probabilities, k=3, labels=labels), 3)
        pd.DataFrame(probabilities, columns=labels).to_csv(
            folder / f"{name}_probabilities.csv", index=False)
    (folder / f"{name}.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(scores)

    # Scores per department
    print(classification_report(correct, predicted, zero_division=0))

    # Plot: which departments get mixed up
    figure, axes = plt.subplots(figsize=(9, 8))
    ConfusionMatrixDisplay.from_predictions(
        correct, predicted, normalize="true", values_format=".2f",
        xticks_rotation=60, colorbar=False, ax=axes)
    axes.set_title(name)
    figure.tight_layout()
    figure.savefig(folder / f"{name}_confusion.png", dpi=150)

    # Wrong predictions, so you can read them
    errors = test.assign(predicted=predicted)
    errors[errors["department"] != errors["predicted"]].to_csv(
        folder / f"{name}_errors.csv", index=False)