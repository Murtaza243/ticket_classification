import pandas as pd

SOURCE = ("hf://datasets/Tobi-Bueck/customer-support-tickets/aa_dataset-tickets-multi-lang-5-2-50-version.csv")

table = pd.read_csv(SOURCE)

print("All tickets:", len(table))
print("Missing values:", table[["subject", "body", "queue", "language"]].isna().sum())
print("tickets per  department and language:", pd.crosstab(table["queue"], table["language"], margins=True))

for language in ["de", "en"]:
    print(f"\nExample ({language}):", table[table["language"] == language]["body"].iloc[0])
