"""Проверка прогноза по исходным строкам из независимой тестовой части."""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from src.churn import load_data, predict_frame, FEATURES

root = Path(__file__).resolve().parent

def verify():
    data, _ = load_data(root / 'data/customer_churn.csv')
    saved = pd.read_csv(root / 'results/test_predictions.csv')
    test = data.set_index('source_row').loc[saved.source_row]
    bundle = joblib.load(root / 'results/model.joblib')
    result = predict_frame(bundle, test[FEATURES])
    p = result.probability.to_numpy()
    left = test.Churn.to_numpy() == 1
    np.testing.assert_array_equal(left, saved.Churn)
    np.testing.assert_allclose(p, saved.probability, atol=1e-10, rtol=0)
    np.testing.assert_array_equal(result.risk_flag, saved.prediction)
    print('Проверено прогнозов:', len(p))
    for cutoff in (0.05, 0.1, 0.25, 0.5):
        flag = p >= cutoff
        print(f'\nПорог {cutoff:.2f} | в списке {flag.sum()} | найдено {(flag & left).sum()}'
              f' | ложных тревог {(flag & ~left).sum()} | пропусков {(~flag & left).sum()}')
        for n in (24, 53, 633, 1979):
            i = test.index.get_loc(n)
            print(f'Строка {n}: оценка {p[i]:.2%}, в списке {int(flag[i])}, уход {int(left[i])}')

if __name__ == '__main__':
    verify()
