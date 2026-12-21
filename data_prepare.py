import pandas as pd

SOURCE = ("hf://datasets/Tobi-Bueck/customer-support-tickets/aa_dataset-tickets-multi-lang-5-2-50-version.csv")

def load_data():
    """
    Load the data and rename the queue to department. 
    """
    table = pd.read_csv(SOURCE)
    table = table.rename(columns={"queue": "department"})
    return table[["subject", "body", "language", "department"]]

def clean_data(table):
    """
    Remove the rows with missing values, combine subject and body, remove duplicates.
    """
    table = table.dropna(subset=["body", "language", "department"]).copy()
    text = table["subject"].fillna("") + ". " + table["body"]
    text = text.str.replace("\\n", " ", regex=False)
    text = text.str.replace(r"\s+", " ", regex=True)
    table["text"] = text.str.strip(". ")

    # Find duplication even if numbers or punctuation differ
    key = table["text"].str.lower().str.replace(r"[\W\d_]+", "", regex=True)
    return table[~key.duplicated()][["text", "language", "department"]]

if __name__ == "__main__":
    raw = load_data()
    tickets = clean_data(raw)
    print(f"{len(raw)} tickets loaded, {len(tickets)} left after cleaning")