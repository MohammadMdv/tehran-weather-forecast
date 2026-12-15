# پیش‌بینی هوای فردای تهران با یادگیری عمیق

پروژه میان‌ترم درس یادگیری عمیق: پیش‌بینی **دمای بیشینه** و **وضعیت هوای** فردای تهران (آفتابی / ابری / بارانی)
با داده‌های روزانه Open-Meteo از ۲۰۱۰ تا ۲۰۲۵، با PyTorch.

- **گزارش:** [`report/report.pdf`](report/report.pdf)
- **نوت‌بوک (همه مراحل):** [`tehran_weather.ipynb`](tehran_weather.ipynb)
- **دموی آنلاین:** https://huggingface.co/spaces/MohammadMDV/tehran-tomorrow-weather

## نتایج روی داده آزمون (۲۰۲۴–۲۰۲۵)

| هدف | بهترین مدل | نتیجه | مدل پایه («فردا = امروز») |
|---|---|---|---|
| دمای بیشینه | LSTM | MAE = ۱٫۳۸ °C | ۱٫۵۱ °C |
| وضعیت هوا | LSTM با وزن‌دهی کلاس‌ها | F1 ماکرو = ۰٫۵۸ | ۰٫۵۵ |

## ساختار

| مسیر | توضیح |
|---|---|
| `tehran_weather.ipynb` | کد مراحل ۱ تا ۵: بررسی داده، مدل‌های پایه، MLP، LSTM و نمودارهای گزارش |
| `tehran_daily.csv` | داده روزانه تهران (اگر نباشد، نوت‌بوک آن را از Open-Meteo دانلود می‌کند) |
| `figs/`، `results.json`، `models/` | نمودارها، معیارها و بهترین مدل‌ها (خروجی نوت‌بوک) |
| `report/` | گزارش فارسی (XeLaTeX) |
| `space/` | دموی Gradio (Gradio-Lite) منتشرشده روی Hugging Face Spaces |

## اجرا

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt jupyter
jupyter nbconvert --to notebook --execute --inplace tehran_weather.ipynb
```

روی GPU حدود دو دقیقه و روی CPU چند دقیقه طول می‌کشد.
