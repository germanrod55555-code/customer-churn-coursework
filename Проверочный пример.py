"""Контрольный пример с вызовом функций проекта."""
import json
import pandas as pd
from src.churn import FEATURES, validate_features
frame = pd.DataFrame([{name: 1 for name in FEATURES}])
clean = validate_features(frame)
result = {'принято строк': len(clean), 'признаков': len(clean.columns)}
frame.loc[0, 'Call Failure'] = -1
try:
    validate_features(frame)
except ValueError as error:
    result['проверка ошибки'] = str(error)
print(json.dumps(result, ensure_ascii=False, indent=2))
