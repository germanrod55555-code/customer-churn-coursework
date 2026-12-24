import csv
from pathlib import Path

folder = Path(__file__).resolve().parent
file = folder / "results/example_predictions.csv"
with file.open(encoding="utf-8-sig") as source:
    rows = list(csv.DictReader(source))

for limit in (0.05, 0.50):
    chosen = []
    for row in rows:
        if float(row["probability"]) >= limit:
            chosen.append(int(row["row_id"]))
    print(limit, chosen)
