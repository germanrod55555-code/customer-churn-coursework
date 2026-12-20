"""Прогноз на десяти строках без изменения исходных файлов."""
from pathlib import Path
from itertools import count
from src.churn import predict_file

base = Path(__file__).resolve().parent
if __name__ == "__main__":
    for number in count(1):
        output = base / "results" / f"Прогноз {number}.csv"
        if not output.exists():
            break
    amount = predict_file(base / "data/example_customers.csv", output, base / "results/model.joblib")
    print("Обработано строк:", amount)
    print("Результат:", output)
