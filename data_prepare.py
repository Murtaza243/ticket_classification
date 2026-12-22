import sqlite3
from pathlib import Path
import pandas as pd
from scipy.sparse import vstack
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import GroupShuffleSplit

DATABASE = Path("data/tickets.db")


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

def find_rewordings(table, threshold=0.5):
    """
    Group tickets with similar wording using TF-IDF cosine similarity and connected components.
    Input:
        table: pandas table with text column
        threshold: minimum cosine similarity to link two tickets into the same group
    Output:
        1D numpy array of group IDs aligned with the rows of table
    """
    vectors = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True).fit_transform(table["text"])
    parts = []
    for start in range(0, vectors.shape[0], 1000):
        similarity = vectors[start:start + 1000] @ vectors.T
        similarity.data[similarity.data < threshold] = 0     # keep only very similar pairs
        similarity.eliminate_zeros()
        parts.append(similarity)
    _, groups = connected_components(vstack(parts), directed=False)
    return groups



def split_data(table):
    """
    Create train, validation and test data.
    Input:
        pandas table
    Output:
        train-, validation-, testset
    """
    table = table.assign(group=find_rewordings(table))
    print(f"{len(table)} tickets in {table['group'].nunique()} groups")

    # A whole group always goes into the same part
    first = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=42)
    train_rows, rest_rows = next(first.split(table, groups=table["group"]))
    train, rest = table.iloc[train_rows], table.iloc[rest_rows]
    second = GroupShuffleSplit(n_splits=1, test_size=0.5, random_state=42)
    validation_rows, test_rows = next(second.split(rest, groups=rest["group"]))
    return pd.concat([
        train.assign(split="train"),
        rest.iloc[validation_rows].assign(split="validation"),
        rest.iloc[test_rows].assign(split="test")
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
            group_id        INTEGER NOT NULL,
            department_id   INTEGER NOT NULL REFERENCES department(id)
        );
    """)
    names = sorted(table["department"].unique())
    ids = {name: i for i, name in enumerate(names, start=1)}
    connection.executemany(
        "INSERT INTO department (name, id) VALUES (?, ?)", ids.items())
    connection.executemany(
        "INSERT INTO ticket (text, language, split, group_id, department_id) VALUES (?, ?, ?, ?, ?)",
        [(row.text, row.language, row.split, int(row.group), ids[row.department])
         for row in table.itertuples()])
    connection.commit()

    print(pd.read_sql("""
        SELECT ticket.split,
               COUNT(*) AS tickets,
               COUNT(DISTINCT ticket.group_id) AS groups,
               ROUND(100.0 * SUM(department.name = 'Technical Support') / COUNT(*), 1)
                   AS technical_support_percent
        FROM ticket
        JOIN department ON department.id = ticket.department_id
        GROUP BY ticket.split
    """, connection).to_string(index=False))
    connection.close()


if __name__ == "__main__":
    raw = load_data()
    tickets = clean_data(raw)
    print(f"{len(raw)} tickets loaded, {len(tickets)} left after cleaning")
    save_data(split_data(tickets))