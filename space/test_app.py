"""بررسی: ساخت ویژگی در دمو باید دقیقاً مثل نوت‌بوک باشد؛ پس روی داده Test همان MAE و F1 نوت‌بوک را می‌گیریم."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
import app

df = pd.read_csv(app.HERE.parent / 'tehran_daily.csv', parse_dates=['time']).set_index('time')
ref = json.load(open(app.HERE.parent / 'results.json'))['test']
test_days = np.where(df.index.year >= 2024)[0]
preds = [app.predict_next_day(df.iloc[i - app.WINDOW:i]) for i in test_days]
mae = np.mean(np.abs([p[0] for p in preds] - df['temperature_2m_max'].values[test_days]))
_, true_cls = app.make_features(df.iloc[test_days])
f1 = f1_score(true_cls, [p[1].argmax() for p in preds], average='macro')
print(f'demo on Test: MAE={mae:.4f} (notebook {ref["mae"]:.4f})  F1={f1:.4f} (notebook {ref["f1"]:.4f})')
assert abs(mae - ref['mae']) < 0.01 and abs(f1 - ref['f1']) < 0.01
print('OK')
