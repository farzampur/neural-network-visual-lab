# Neural Network Visual Lab
## آزمایشگاه تصویری و پروژه‌محور هوش مصنوعی

این مخزن یک مسیر عملی برای یادگیری شبکه‌های عصبی و بینایی ماشین با Python است. در هر درس یک مفهوم تازه معرفی می‌شود، کد اجرا می‌شود، خروجی بررسی می‌شود و هنرجو با تمرین و آزمون یادگیری را تثبیت می‌کند.

## وضعیت پروژه

| مسیر | تعداد درس | کد نمونه | مستندات | وضعیت |
|---|---:|---:|---:|---|
| [آموزش اول: مبانی شبکه عصبی](آموزش%20اول/README.md) | ۱۰ | ۱۰ | ۱۰ | آماده برای اجرای آموزشی |
| [آموزش دوم: بینایی ماشین](آموزش%20دوم/README.md) | ۱۲ | ۱۲ | ۱۲ | آماده برای اجرای آموزشی |
| فصل سوم: یادگیری عمیق | ۱۲ عنوان | — | نقشه کلی | در حال توسعه |

برای هر یک از ۲۲ درس اول، فایل نمونه `lesson.py`، تمرین `exercise.py`، آزمون `quiz.md` و نمودار مفهومی اختصاصی فراهم شده است. فصل سوم هنوز پیاده‌سازی اجرایی کامل ندارد.

## شروع سریع

### آموزش اول
```bash
cd "آموزش اول"
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.generate_figures
python -m src.generate_videos --output-dir outputs/videos
streamlit run app/dashboard.py
```

### آموزش دوم
```bash
cd "آموزش دوم"
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m src.generate_artifacts
streamlit run app/camera_app.py
```

پس از اجرای Streamlit، نشانی محلی را در مرورگر باز کنید. برای استفاده از دوربین مجوز دسترسی لازم است؛ در نبود دوربین می‌توان از تصویر ذخیره‌شده استفاده کرد.

## آموزش اول: شبکه عصبی از صفر
۱۰ درس از تولید داده تصویری و نورون مصنوعی تا لایه‌ها، وزن‌ها، یادگیری، Loss، پس‌انتشار، آزمون و معیارهای ارزیابی.
- [صفحه کامل آموزش اول](آموزش%20اول/README.md)
- [مجموعه داده نمونه](آموزش%20اول/outputs/figures/sample-dataset.png)
- [نمودار Loss](آموزش%20اول/outputs/figures/training-loss.png)
- [نمودار Accuracy](آموزش%20اول/outputs/figures/training-accuracy.png)
- [ماتریس درهم‌ریختگی](آموزش%20اول/outputs/figures/test-confusion-matrix.png)
- [توزیع وزن‌ها](آموزش%20اول/outputs/figures/weight-distribution.png)
- [ویدئوی آموزش](آموزش%20اول/outputs/videos/training.mp4) | [ویدئوی آزمون](آموزش%20اول/outputs/videos/testing.mp4)
- [معماری و جریان اتصالات](آموزش%20اول/docs/network-architecture.md)

## آموزش دوم: بینایی ماشین
۱۲ درس از خواندن تصویر و دوربین تا آستانه‌گذاری، کانتور، برش اشکال، اتصال به شبکه، شمارش، کادرگذاری، امتیاز اطمینان و پروژه نهایی.
- [صفحه کامل آموزش دوم](آموزش%20دوم/README.md)
- [نمودار معماری شبکه](آموزش%20دوم/outputs/figures/network-architecture.png)
- [نمودار Loss](آموزش%20دوم/outputs/figures/training-loss.png)
- [نمودار Accuracy](آموزش%20دوم/outputs/figures/training-accuracy.png)
- [ویدئوی آموزش](آموزش%20دوم/outputs/videos/training-progress.mp4) | [ویدئوی جریان تشخیص](آموزش%20دوم/outputs/videos/detection-pipeline.mp4)
- [مدل آموزش‌دیده](آموزش%20دوم/outputs/models/shapes_mlp.npz)

## فصل سوم: نقشه توسعه یادگیری عمیق
۱) تفاوت شبکه کم‌عمق و عمیق، ۲) تنسورها، ۳) اولین مدل Keras، ۴) طبقه‌بندی ارقام، ۵) CNN، ۶) Feature Maps، ۷) بیش‌برازش، ۸) افزایش داده، ۹) انتقال یادگیری، ۱۰) ارزیابی، ۱۱) توضیح‌پذیری، ۱۲) پروژه سبک روی CPU. این فصل تا زمان اضافه‌شدن کد، تمرین و آزمون، در حال توسعه است.

## قالب استاندارد هر درس
- هدف و پیش‌نیاز
- توضیح مفهومی و نمودار
- کد نمونه قابل اجرا
- تمرین مستقل و چالش
- آزمون کوتاه و پاسخ پیشنهادی
- محدودیت‌ها و ارتباط با درس بعد

## وابستگی‌ها و اجرا
هر فصل فایل `requirements.txt` جداگانه دارد. Python 3.10 یا 3.11 پیشنهاد می‌شود. آزمون‌های خودکار هر فصل در پوشه `tests/` قرار دارند:
```bash
cd "آموزش اول" && python -m pytest -q
cd "../آموزش دوم" && python -m pytest -q
```

## GitHub Actions
Workflow در `.github/workflows/ci-videos.yml` وابستگی‌ها را نصب می‌کند، تست‌ها را اجرا می‌کند، نمودارها و ویدئوها را می‌سازد و خروجی‌ها را منتشر می‌کند. [مشاهده اجرای Actions](../../actions).

## محدودیت علمی
داده‌های تولیدشده برای آموزش و مقایسه کنترل‌شده‌اند؛ دقت روی این داده‌ها معادل عملکرد در تصاویر واقعی پیچیده نیست. نسخه فعلی بینایی ماشین برای اشکال جدا از هم و پس‌زمینه نسبتاً ساده مناسب‌تر است و در نور شدیداً نامتوازن، سایه، هم‌پوشانی و پس‌زمینه شلوغ ممکن است خطا کند.
