import pandas as pd
import sqlite3
from pathlib import Path
from sklearn.model_selection import train_test_split


SOURCE = ("hf://datasets/Tobi-Bueck/customer-support-tickets/aa_dataset-tickets-multi-lang-5-2-50-version.csv")
DATABASE = Path("data/tickets.db")

def load_data():
    """
    Load the data and rename the queue to department.
    Input:
        None
    Output:
        pandas table
    """
    table = pd.read_csv(SOURCE)
    table = table.rename(columns={"queue": "department"})
    return table[["subject", "body", "language", "department"]]

def clean_data(table):
    """
    Remove the rows with missing values, combine subject and body, remove duplicates.
    Input: 
        pandas table
    Output:
        pandas table
    """
    table = table.dropna(subset=["body", "language", "department"]).copy()
    text = table["subject"].fillna("") + ". " + table["body"]
    text = text.str.replace("\\n", " ", regex=False)
    text = text.str.replace(r"\s+", " ", regex=True)
    table["text"] = text.str.strip(". ")

    # Find duplication even if numbers or punctuation differ
    key = table["text"].str.lower().str.replace(r"[\W\d_]+", "", regex=True)
    return table[~key.duplicated()][["text", "language", "department"]]

def split_data(table):
    """
    Create train, validation and test data.
    Input:
        pandas table
    Output:
        train-, validation-, testset

    """
    groups = table["department"] + " " + table["language"]
    train, rest = train_test_split(table, test_size=0.3, stratify=groups, random_state=42)
    validation, test = train_test_split(rest, test_size=0.5, stratify=groups[rest.index], random_state=42)
    return pd.concat([
        train.assign(split="train"),
        validation.assign(split="validation"),
        test.assign(split="test")
    ])

def save_data(table):
    """
    Save tickets and departments to a SQLite database and print a summary.
    Input:
        pandas table
    Output:
        None
    """
    DATABASE.parent.mkdir(exist_ok=True)
    DATABASE.unlink(missing_ok=True)
    connection = sqlite3.connect(DATABASE)
    connection.executescript("""
        CREATE TABLE department (
            id      INTEGER PRIMARY KEY,
            name    TEXT UNIQUE NOT NULL
        );
        CREATE TABLE ticket(
            id              INTEGER PRIMARY KEY,
            text            TEXT NOT NULL,
            language        TEXT NOT NULL,
            split           TEXT NOT NULL,
            department_id   INTEGER NOT NULL REFERENCES department(id)
        );
    """)
    names = sorted(table["department"].unique())
    ids = {name: i for i, name in enumerate(names, start=1)}
    connection.executemany("INSERT INTO department (name, id) VALUES (?, ?)", ids.items())
    connection.executemany("INSERT INTO ticket (text, language, split, department_id) VALUES (?, ?, ?, ?)",
                           [(row.text, row.language, row.split, ids[row.department])
                            for row in table.itertuples()])
    connection.commit()

    print(pd.read_sql("""
        SELECT  department.name AS department,
                SUM(ticket.language = 'de') AS german,
                SUM(ticket.language = 'en') AS english,
                COUNT(*) AS tickets
        FROM ticket
        JOIN department ON department.id = ticket.department_id
        GROUP BY department.name
        ORDER BY tickets DESC
    """, connection).to_string(index=False))
    connection.close()


if __name__ == "__main__":
    raw = load_data()
    tickets = clean_data(raw)
    print(f"{len(raw)} tickets loaded, {len(tickets)} left after cleaning")
    save_data(split_data(tickets))