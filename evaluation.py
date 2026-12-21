import json
import sqlite3 
from pathlib import Path 
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score)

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

def evaluate(name, test, predicted):
    """
    Evaluate model predictions, save metrics, confusion matrix, and errors.
    Input:
        name: model name string
        test: pandas table with department and language columns
        predicted: sequence or series of predicted departments
    Output:
        None
    """
    folder = Path("results")
    folder.mkdir(exist_ok=True)
    correct = test["department"]
    predicted = pd.Series(list(predicted), index=test.index)

    # Main Scores, overall and per language
    scores = {
        "model" : name,
        "accuracy" : round(accuracy_score(correct, predicted), 3),
        "f1_score" : round(f1_score(correct, predicted, average="macro"), 3),
    }
    for language in ["de", "en"]:
        rows = test["language"] == language
        scores[f"f1_score_{language}"] = round(f1_score(correct[rows], predicted[rows], average="macro"), 3)
    (folder / f"{name}.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(scores)

    # Score per department
    print(classification_report(correct, predicted, zero_division=0))

    # Plot conf matirx
    figure, axes = plt.subplots(figsize=(10, 8))
    ConfusionMatrixDisplay.from_predictions(correct,
                                            predicted,
                                            normalize="true",
                                            values_format=".2f",
                                            xticks_rotation=60,
                                            colorbar=False,
                                            ax=axes)
    axes.set_title(name)
    figure.tight_layout()
    figure.savefig(folder / f"{name}_confusion.png", dpi=150)

    # Save the wrong prediction in csv file
    errors = test.assign(predicted=predicted)
    errors[errors["department"] != errors["predicted"]].to_csv(folder / f"{name}_errors.csv", index=False)