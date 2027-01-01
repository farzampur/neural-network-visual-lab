# آموزش دوم: تشخیص اشکال در تصویر واقعی

این مرحله مدل مربع/دایره را روی تصاویر تولیدشده آموزش می‌دهد و سپس در تصویر واقعی، اشیای جدا از پس‌زمینه را با OpenCV پیدا می‌کند. هر ناحیهٔ پیدا‌شده به ورودی ۱۶×۱۶ تبدیل و با شبکهٔ عصبی طبقه‌بندی می‌شود.

## اجرا
```bash
pip install -r requirements.txt
python -m src.generate_artifacts
streamlit run app/camera_app.py
```

در گوشی، صفحهٔ برنامه را در مرورگر باز کنید و مجوز دوربین را بدهید. امکان انتخاب تصویر از گالری نیز وجود دارد.

## خروجی‌ها
- `outputs/models/shapes_mlp.npz`: وزن‌های مدل آموزش‌دیده
- `outputs/figures/training-loss.png`: نمودار خطا
- `outputs/figures/training-accuracy.png`: نمودار دقت
- `outputs/figures/network-architecture.png`: گراف ساختار شبکه
- `outputs/videos/training-progress.mp4`: ویدئوی آموزش
- `outputs/videos/detection-pipeline.mp4`: ویدئوی جریان تشخیص

## محدودیت‌ها
نسخهٔ اولیه از آستانه‌گذاری و کانتورهای خارجی استفاده می‌کند؛ بنابراین برای اشکال جدا از هم، با کنتراست مناسب و بدون هم‌پوشانی طراحی شده است. برای صحنه‌های پیچیده‌تر باید از روش‌های تشخیص شیء پیشرفته‌تر استفاده شود.
