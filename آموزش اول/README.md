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


## فهرست درس‌های مستقل
هر درس شامل هدف، توضیح مفهومی، تصویر مرتبط، کد پیشنهادی، آزمایش دانش‌آموز و چالش است.

- [درس 01: مربع یا دایره؟ تولید داده](../%D8%AF%D8%B1%D8%B3%2001%20-%20%D9%85%D8%B1%D8%A8%D8%B9%20%DB%8C%D8%A7%20%D8%AF%D8%A7%DB%8C%D8%B1%D9%87%D8%9F%20%D8%AA%D9%88%D9%84%DB%8C%D8%AF%20%D8%AF%D8%A7%D8%AF%D9%87/README.md)
- [درس 02: اولین نورون مصنوعی](../%D8%AF%D8%B1%D8%B3%2002%20-%20%D8%A7%D9%88%D9%84%DB%8C%D9%86%20%D9%86%D9%88%D8%B1%D9%88%D9%86%20%D9%85%D8%B5%D9%86%D9%88%D8%B9%DB%8C/README.md)
- [درس 03: چند نورون در کنار هم](../%D8%AF%D8%B1%D8%B3%2003%20-%20%DA%86%D9%86%D8%AF%20%D9%86%D9%88%D8%B1%D9%88%D9%86%20%D8%AF%D8%B1%20%DA%A9%D9%86%D8%A7%D8%B1%20%D9%87%D9%85/README.md)
- [درس 04: وزن اتصالات](../%D8%AF%D8%B1%D8%B3%2004%20-%20%D9%88%D8%B2%D9%86%20%D8%A7%D8%AA%D8%B5%D8%A7%D9%84%D8%A7%D8%AA/README.md)
- [درس 05: شروع یادگیری شبکه](../%D8%AF%D8%B1%D8%B3%2005%20-%20%D8%B4%D8%B1%D9%88%D8%B9%20%DB%8C%D8%A7%D8%AF%DA%AF%DB%8C%D8%B1%DB%8C%20%D8%B4%D8%A8%DA%A9%D9%87/README.md)
- [درس 06: خطا یا Loss](../%D8%AF%D8%B1%D8%B3%2006%20-%20%D8%AE%D8%B7%D8%A7%20%DB%8C%D8%A7%20Loss/README.md)
- [درس 07: اصلاح وزن‌ها و پس‌انتشار](../%D8%AF%D8%B1%D8%B3%2007%20-%20%D8%A7%D8%B5%D9%84%D8%A7%D8%AD%20%D9%88%D8%B2%D9%86%E2%80%8C%D9%87%D8%A7%20%D9%88%20%D9%BE%D8%B3%E2%80%8C%D8%A7%D9%86%D8%AA%D8%B4%D8%A7%D8%B1/README.md)
- [درس 08: آزمون با شکل‌های جدید](../%D8%AF%D8%B1%D8%B3%2008%20-%20%D8%A2%D8%B2%D9%85%D9%88%D9%86%20%D8%A8%D8%A7%20%D8%B4%DA%A9%D9%84%E2%80%8C%D9%87%D8%A7%DB%8C%20%D8%AC%D8%AF%DB%8C%D8%AF/README.md)
- [درس 09: مشاهده تغییر وزن‌ها](../%D8%AF%D8%B1%D8%B3%2009%20-%20%D9%85%D8%B4%D8%A7%D9%87%D8%AF%D9%87%20%D8%AA%D8%BA%DB%8C%DB%8C%D8%B1%20%D9%88%D8%B2%D9%86%E2%80%8C%D9%87%D8%A7/README.md)
- [درس 10: مسابقه تشخیص شکل و گزارش دقت](../%D8%AF%D8%B1%D8%B3%2010%20-%20%D9%85%D8%B3%D8%A7%D8%A8%D9%82%D9%87%20%D8%AA%D8%B4%D8%AE%DB%8C%D8%B5%20%D8%B4%DA%A9%D9%84%20%D9%88%20%DA%AF%D8%B2%D8%A7%D8%B1%D8%B4%20%D8%AF%D9%82%D8%AA/README.md)
