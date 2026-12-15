---
title: Tehran Tomorrow Weather
emoji: 🌤️
colorFrom: blue
colorTo: yellow
sdk: static
app_file: index.html
pinned: false
---

# پیش‌بینی هوای فردای تهران

دموی تمرین اختیاری پروژه میان‌ترم یادگیری عمیق. داده ۱۴ روز اخیر تهران از Open-Meteo (Forecast API با `past_days`)
گرفته می‌شود و دو مدل LSTM دمای بیشینه و وضعیت هوای فردا (آفتابی/ابری/بارانی) را پیش‌بینی می‌کنند.

این دمو با **Gradio-Lite** ساخته شده و کد پایتون داخل مرورگر اجرا می‌شود (بار اول حدود ۱۰ تا ۳۰ ثانیه طول می‌کشد).

- `index.html`: صفحه Gradio-Lite
- `app.py`: دمو (مدل LSTM با NumPy، چون PyTorch در مرورگر اجرا نمی‌شود)
- `weights.npz`، `norm.json`: وزن‌های مدل‌های ذخیره‌شده در نوت‌بوک و آمار نرمال‌سازی
- `test_app.py`: بررسی اینکه دمو روی داده Test همان نتیجه نوت‌بوک را می‌دهد (فقط داخل پوشه پروژه اجرا می‌شود)
