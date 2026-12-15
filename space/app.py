"""دموی پیش‌بینی هوای فردای تهران با مدل‌های LSTM آموزش‌دیده در نوت‌بوک پروژه.

با Gradio-Lite داخل مرورگر اجرا می‌شود (PyTorch در مرورگر نیست)، پس محاسبه LSTM با NumPy انجام می‌شود
و وزن‌ها همان وزن‌های ذخیره‌شده در نوت‌بوک هستند (weights.npz).
"""
import json
import sys
import urllib.request
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd

HERE = Path(__file__).parent if '__file__' in globals() else Path.cwd()
WINDOW = 14
CLASS_FA = ['☀️ آفتابی', '☁️ ابری', '🌧️ بارانی']
URL = ('https://api.open-meteo.com/v1/forecast?latitude=35.69&longitude=51.39'
       f'&past_days={WINDOW}&forecast_days=1&timezone=Asia%2FTehran'
       '&hourly=temperature_2m,relative_humidity_2m,pressure_msl,cloud_cover,wind_speed_10m,precipitation')


W = dict(np.load(HERE / 'weights.npz'))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def lstm_model(prefix, x, layers=2):
    """همان مدل نوت‌بوک (مرحله ۴) در حالت ارزیابی: LSTM دولایه و لایه خطی روی آخرین گام. x: (14, 13)"""
    seq = x
    for l in range(layers):
        w_ih, w_hh = W[f'{prefix}/rnn.weight_ih_l{l}'], W[f'{prefix}/rnn.weight_hh_l{l}']
        b = W[f'{prefix}/rnn.bias_ih_l{l}'] + W[f'{prefix}/rnn.bias_hh_l{l}']
        h = c = np.zeros(w_hh.shape[1], dtype=np.float32)
        out = []
        for xt in seq:
            i, f, g, o = np.split(w_ih @ xt + w_hh @ h + b, 4)      # ترتیب دروازه‌ها در PyTorch: i, f, g, o
            c = sigmoid(f) * c + sigmoid(i) * np.tanh(g)
            h = sigmoid(o) * np.tanh(c)
            out.append(h)
        seq = out
    return W[f'{prefix}/head.1.weight'] @ h + W[f'{prefix}/head.1.bias']


norm = json.load(open(HERE / 'norm.json'))
FEATURES, INPUT_COLS = list(norm['mu']), norm['input_cols']
MU, SD = pd.Series(norm['mu']), pd.Series(norm['sd'])


def hourly_to_daily(h):
    """تبدیل داده ساعتی به روزانه، دقیقاً مثل کد دانلود در نوت‌بوک."""
    h = h.assign(time=pd.to_datetime(h['time']))
    d = h.groupby(h['time'].dt.date).agg(
        temperature_2m_max=('temperature_2m', 'max'), temperature_2m_min=('temperature_2m', 'min'),
        temperature_2m_mean=('temperature_2m', 'mean'), relative_humidity_2m_mean=('relative_humidity_2m', 'mean'),
        pressure_msl_mean=('pressure_msl', 'mean'), cloud_cover_mean=('cloud_cover', 'mean'),
        wind_speed_10m_max=('wind_speed_10m', 'max'), precipitation_sum=('precipitation', 'sum'))
    d.index = pd.to_datetime(d.index)
    return d


def make_features(daily):
    """ساخت ۱۳ ویژگی هر روز با آمار نرمال‌سازی داده آموزش."""
    d = daily[FEATURES].copy()
    label = np.select([d['precipitation_sum'] >= 1, d['cloud_cover_mean'] >= 60], [2, 1], default=0)
    doy = d.index.day_of_year
    d['doy_sin'] = np.sin(2 * np.pi * doy / 365.25)
    d['doy_cos'] = np.cos(2 * np.pi * doy / 365.25)
    for c in range(3):
        d[f'is_{c}'] = (label == c).astype(float)
    d[FEATURES] = (d[FEATURES] - MU) / SD
    return d[INPUT_COLS].values.astype(np.float32), label


def predict_next_day(daily):
    """ورودی: دست‌کم ۱۴ روز داده روزانه؛ خروجی: دمای بیشینه و احتمال کلاس‌های روز بعد از آخرین روز."""
    x, _ = make_features(daily.iloc[-WINDOW:])
    tmax = lstm_model('temp', x)[0] * SD['temperature_2m_max'] + MU['temperature_2m_max']
    logits = lstm_model('cls', x)
    probs = np.exp(logits - logits.max())
    return float(tmax), probs / probs.sum()


async def fetch_json(url):
    if sys.platform == 'emscripten':          # داخل مرورگر (Pyodide) urllib کار نمی‌کند
        from pyodide.http import pyfetch
        return await (await pyfetch(url)).json()
    return json.load(urllib.request.urlopen(url, timeout=30))


async def run():
    data = await fetch_json(URL)
    daily = hourly_to_daily(pd.DataFrame(data['hourly'])).dropna()
    # «امروز» به وقت تهران از اختلاف ساعتی که خود Open-Meteo برمی‌گرداند (در مرورگر داده منطقه زمانی نداریم)
    today = (pd.Timestamp.now('UTC').tz_localize(None) + pd.Timedelta(seconds=data['utc_offset_seconds'])).normalize()
    daily = daily[daily.index <= today]           # پنجره ۱۴ روزه تا امروز (ساعت‌های باقی‌مانده امروز از پیش‌بینی است)
    if len(daily) < WINDOW:
        raise gr.Error('داده کافی از Open-Meteo دریافت نشد؛ کمی بعد دوباره امتحان کنید.')
    tmax, probs = predict_next_day(daily)
    tomorrow = (daily.index[-1] + pd.Timedelta(days=1)).date()
    _, labels = make_features(daily.iloc[-WINDOW:])

    summary = (f'<div dir="rtl">\n\n### پیش‌بینی فردا ({tomorrow})\n\n'
               f'**دمای بیشینه:** {tmax:.1f} درجه سانتی‌گراد\n\n'
               f'**وضعیت هوا:** {CLASS_FA[int(probs.argmax())]}\n\n</div>')
    table = daily.iloc[-WINDOW:].reset_index(names='date')
    table = pd.DataFrame({'تاریخ': table['date'].dt.date.astype(str),
                          'دمای بیشینه': table['temperature_2m_max'].round(1),
                          'دمای کمینه': table['temperature_2m_min'].round(1),
                          'ابرناکی٪': table['cloud_cover_mean'].round(0),
                          'بارش (mm)': table['precipitation_sum'].round(1),
                          'وضعیت': [CLASS_FA[l] for l in labels]})
    return summary, {CLASS_FA[i]: float(p) for i, p in enumerate(probs)}, table


with gr.Blocks(title='پیش‌بینی هوای فردای تهران') as demo:
    gr.Markdown('<div dir="rtl">\n\n# پیش‌بینی هوای فردای تهران ☀️☁️🌧️\n\n'
                'هوای ۱۴ روز اخیر تهران از Open-Meteo (Forecast API با پارامتر past_days) گرفته می‌شود و دو مدل LSTM '
                'دمای بیشینه و وضعیت هوای فردا را پیش‌بینی می‌کنند. ساعت‌های باقی‌مانده امروز از پیش‌بینی Open-Meteo است.\n\n</div>')
    btn = gr.Button('پیش‌بینی دوباره', variant='primary')
    with gr.Row():
        out_md = gr.Markdown()
        out_probs = gr.Label(label='احتمال هر وضعیت')
    out_table = gr.Dataframe(label='داده ۱۴ روز اخیر (ورودی مدل)', interactive=False, max_height=700)
    btn.click(run, outputs=[out_md, out_probs, out_table])
    demo.load(run, outputs=[out_md, out_probs, out_table])

if __name__ == '__main__':
    demo.launch()
