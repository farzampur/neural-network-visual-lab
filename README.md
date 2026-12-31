# Neural Network Visual Lab

یک آزمایشگاه آموزشی و تعاملی برای مشاهدهٔ یادگیری شبکهٔ عصبی در مسئلهٔ تشخیص **مربع و دایره**؛ شامل نمایش گراف شبکه، تغییر وزن‌ها، نمودارهای Loss و Accuracy، آزمون نمونه‌های جدید و تولید ویدئوی MP4 از آموزش و آزمون.

## قابلیت‌ها
- رابط وب با Streamlit و رسم شبکه با وزن‌های مثبت/منفی و اندازهٔ متناسب با قدرمطلق وزن.
- شبکهٔ عصبی تمام‌متصل پیاده‌سازی‌شده با NumPy (بدون وابستگی به TensorFlow برای اجرای سبک و قابل‌تکرار).
- داده‌های تصویری مصنوعی مربع/دایره با نویز و جابه‌جایی تصادفی.
- نمایش مراحل Forward و Backpropagation، وزن‌ها، Loss و Accuracy.
- ارزیابی روی دادهٔ آزمون و پیش‌بینی تصویر آپلودشده یا تصویر ترسیمی.
- تولید دو ویدئوی MP4: روند آموزش و روند آزمون.
- آزمون‌های خودکار و GitHub Actions برای تست و ساخت ویدئوها.

## معماری شبکه و جریان اتصالات

نمودار جریان داده، معماری لایه‌ها، اتصالات Fully Connected و چرخهٔ Forward/Backpropagation در [مستند معماری شبکه](docs/network-architecture.md) قرار دارد.

## اجرای محلی
Python 3.10 یا 3.11 پیشنهاد می‌شود.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m src.generate_videos --output-dir outputs/videos
streamlit run app/dashboard.py
```

## ساختار
```text
app/                 رابط تعاملی Streamlit
src/                 تولید داده، شبکه، ارزیابی و ویدئو
tests/               آزمون‌های خودکار
outputs/videos/      ویدئوهای MP4 ساخته‌شده
.github/workflows/   آزمون و تولید ویدئو در GitHub Actions
```

## ویدئوهای عمومی
ویدئوهای آموزش و آزمون پس از اجرای موفق GitHub Actions در مسیر `outputs/videos/` به شاخهٔ اصلی commit می‌شوند و بدون نیاز به ورود به حساب GitHub قابل مشاهده‌اند:

- [پخش/مشاهده ویدئوی آموزش شبکه عصبی](https://raw.githubusercontent.com/farzampur/neural-network-visual-lab/main/outputs/videos/training.mp4)
- [پخش/مشاهده ویدئوی آزمون شبکه عصبی](https://raw.githubusercontent.com/farzampur/neural-network-visual-lab/main/outputs/videos/testing.mp4)

همچنین نسخهٔ فشردهٔ هر اجرای workflow به‌عنوان Artifact برای دریافت نگهداری می‌شود.

## نکتهٔ علمی
این پروژه یک محیط آموزشی و نمایشی است؛ نتایج روی داده‌های مصنوعی مربع/دایره، معیار عملکرد یک سامانهٔ واقعی بینایی ماشین محسوب نمی‌شوند. تقسیم آموزش/آزمون جداگانه است و seed ثابت برای بازتولید نتایج استفاده می‌شود.
