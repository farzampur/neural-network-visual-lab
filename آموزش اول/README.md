# Neural Network Visual Lab

آزمایشگاه آموزشی و تعاملی برای مشاهدهٔ یادگیری یک شبکهٔ عصبی در مسئلهٔ تشخیص **مربع و دایره**. این مخزن کد، مستند معماری، نمودارهای قابل بازتولید، ویدئوهای آموزش و آزمون و داشبورد تعاملی را به‌صورت عمومی منتشر می‌کند.

## مشاهدهٔ سریع خروجی‌ها

### نمودارهای آموزش و ارزیابی

| خروجی | تصویر |
|---|---|
| روند کاهش خطا (Loss) | [PNG](outputs/figures/training-loss.png) · [SVG](outputs/figures/training-loss.svg) |
| روند دقت آموزش (Accuracy) | [PNG](outputs/figures/training-accuracy.png) · [SVG](outputs/figures/training-accuracy.svg) |
| ماتریس درهم‌ریختگی دادهٔ آزمون | [PNG](outputs/figures/test-confusion-matrix.png) · [SVG](outputs/figures/test-confusion-matrix.svg) |
| توزیع وزن‌های یادگرفته‌شده | [PNG](outputs/figures/weight-distribution.png) · [SVG](outputs/figures/weight-distribution.svg) |
| نمونه‌هایی از داده‌های ورودی | [PNG](outputs/figures/sample-dataset.png) · [SVG](outputs/figures/sample-dataset.svg) |

### ویدئوهای نمایشی

- [مشاهدهٔ ویدئوی روند آموزش شبکه (MP4)](outputs/videos/training.mp4)
- [مشاهدهٔ ویدئوی آزمون نمونه‌ها (MP4)](outputs/videos/testing.mp4)

### معماری و جریان اتصالات

- [نمودار جریان کلی سامانه، لایه‌ها و اتصالات Fully Connected، و چرخهٔ Forward/Backpropagation](docs/network-architecture.md)
- [کد داشبورد تعاملی](app/dashboard.py)

## قابلیت‌ها

- شبکهٔ عصبی تمام‌متصل یک‌لایهٔ پنهان با NumPy.
- ورودی تصویر 16×16 (۲۵۶ ویژگی)، ۲۴ نورون پنهان با ReLU و یک نورون خروجی با Sigmoid.
- نمایش روند Loss و Accuracy، وزن‌ها و ساختار شبکه.
- آزمون تصویر بارگذاری‌شده یا نمونهٔ ترسیمی.
- تولید نمودارهای PNG و SVG و ویدئوهای MP4 از اجرای قطعی و قابل تکرار.
- تست خودکار و تولید خروجی‌ها با GitHub Actions.

## معماری شبکه

در پیکربندی پیش‌فرض، لایهٔ ورودی ۲۵۶ ویژگی دارد و به ۲۴ نورون پنهان متصل است؛ این لایه نیز به یک نورون خروجی متصل می‌شود. بنابراین شبکه دارای ۶٬۱۶۸ وزن و ۲۵ بایاس است. نمودار کامل در [مستند معماری](docs/network-architecture.md) آمده است.

## اجرای محلی

Python 3.10 یا 3.11 پیشنهاد می‌شود.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python -m src.generate_figures
python -m src.generate_videos --output-dir outputs/videos
streamlit run app/dashboard.py
```

## ساختار مخزن

```text
app/                    داشبورد تعاملی Streamlit
src/                    تولید داده، مدل و سازندهٔ نمودار/ویدئو
tests/                  آزمون‌های خودکار
docs/                   مستند معماری و نمودار جریان اتصالات
outputs/figures/        نمودارهای PNG و SVG
outputs/videos/         ویدئوهای MP4
.github/workflows/      تست و انتشار خودکار خروجی‌ها
```

## تولید و انتشار خودکار

با هر Push (به‌جز تغییرات صرفاً در خروجی ویدئوها) یا اجرای دستی workflow:
1. تست‌های خودکار اجرا می‌شوند.
2. نمودارهای آموزش، ارزیابی، توزیع وزن و نمونه‌داده تولید می‌شوند.
3. ویدئوهای آموزش و آزمون ساخته می‌شوند.
4. فایل‌های خروجی در مسیرهای `outputs/figures/` و `outputs/videos/` به شاخهٔ اصلی commit می‌شوند.
5. نسخهٔ خروجی‌ها به‌عنوان Artifact اجرای Actions نیز نگهداری می‌شود.

[مشاهدهٔ اجرای GitHub Actions](../../actions/workflows/ci-videos.yml)

## نکتهٔ علمی

داده‌های این پروژه به‌صورت برنامه‌ای و مصنوعی برای آموزش و نمایش رفتار شبکه در تشخیص مربع/دایره ساخته می‌شوند. بنابراین نمودارها و معیارها برای بررسی روند الگوریتم در محیط آموزشی مناسب‌اند و نباید به‌عنوان معیار عملکرد یک سامانهٔ واقعی بینایی ماشین یا دادهٔ دنیای واقعی تفسیر شوند. خروجی‌ها با seed ثابت بازتولیدپذیرند.
