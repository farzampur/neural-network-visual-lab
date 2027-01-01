# آموزش اول: مبانی شبکه عصبی — از صفر تا تشخیص شکل

در این فصل شبکه عصبی را با مسئله ملموس تشخیص مربع و دایره می‌آموزیم. مسیر از داده و نورون آغاز می‌شود و به یادگیری، محاسبه خطا، پس‌انتشار و ارزیابی می‌رسد.

## هدف‌های فصل
- تبدیل تصویر به بردار ویژگی
- فهم نورون، وزن، بایاس و تابع فعال‌سازی
- مشاهده روند یادگیری و کاهش Loss
- آشنایی با گرادیان و پس‌انتشار
- ارزیابی مدل روی داده آزمون مستقل

## راه‌اندازی
```bash
cd "آموزش اول"
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
```

## اجرای پروژه
```bash
python -m src.generate_figures
python -m src.generate_videos --output-dir outputs/videos
streamlit run app/dashboard.py
```

## فهرست درس‌ها
- [درس 01: مربع یا دایره؟ تولید داده](درس%2001%20-%20%D9%85%D8%B1%D8%A8%D8%B9%20%DB%8C%D8%A7%20%D8%AF%D8%A7%DB%8C%D8%B1%D9%87%D8%9F%20%D8%AA%D9%88%D9%84%DB%8C%D8%AF%20%D8%AF%D8%A7%D8%AF%D9%87/README.md)
- [درس 02: اولین نورون مصنوعی](درس%2002%20-%20%D8%A7%D9%88%D9%84%DB%8C%D9%86%20%D9%86%D9%88%D8%B1%D9%88%D9%86%20%D9%85%D8%B5%D9%86%D9%88%D8%B9%DB%8C/README.md)
- [درس 03: چند نورون در کنار هم](درس%2003%20-%20%DA%86%D9%86%D8%AF%20%D9%86%D9%88%D8%B1%D9%88%D9%86%20%D8%AF%D8%B1%20%DA%A9%D9%86%D8%A7%D8%B1%20%D9%87%D9%85/README.md)
- [درس 04: وزن اتصالات](درس%2004%20-%20%D9%88%D8%B2%D9%86%20%D8%A7%D8%AA%D8%B5%D8%A7%D9%84%D8%A7%D8%AA/README.md)
- [درس 05: شروع یادگیری شبکه](درس%2005%20-%20%D8%B4%D8%B1%D9%88%D8%B9%20%DB%8C%D8%A7%D8%AF%DA%AF%DB%8C%D8%B1%DB%8C%20%D8%B4%D8%A8%DA%A9%D9%87/README.md)
- [درس 06: خطا یا Loss](درس%2006%20-%20%D8%AE%D8%B7%D8%A7%20%DB%8C%D8%A7%20Loss/README.md)
- [درس 07: اصلاح وزن‌ها و پس‌انتشار](درس%2007%20-%20%D8%A7%D8%B5%D9%84%D8%A7%D8%AD%20%D9%88%D8%B2%D9%86%E2%80%8C%D9%87%D8%A7%20%D9%88%20%D9%BE%D8%B3%E2%80%8C%D8%A7%D9%86%D8%AA%D8%B4%D8%A7%D8%B1/README.md)
- [درس 08: آزمون با شکل‌های جدید](درس%2008%20-%20%D8%A2%D8%B2%D9%85%D9%88%D9%86%20%D8%A8%D8%A7%20%D8%B4%DA%A9%D9%84%E2%80%8C%D9%87%D8%A7%DB%8C%20%D8%AC%D8%AF%DB%8C%D8%AF/README.md)
- [درس 09: مشاهده تغییر وزن‌ها](درس%2009%20-%20%D9%85%D8%B4%D8%A7%D9%87%D8%AF%D9%87%20%D8%AA%D8%BA%DB%8C%DB%8C%D8%B1%20%D9%88%D8%B2%D9%86%E2%80%8C%D9%87%D8%A7/README.md)
- [درس 10: مسابقه تشخیص شکل و گزارش دقت](درس%2010%20-%20%D9%85%D8%B3%D8%A7%D8%A8%D9%82%D9%87%20%D8%AA%D8%B4%D8%AE%DB%8C%D8%B5%20%D8%B4%DA%A9%D9%84%20%D9%88%20%DA%AF%D8%B2%D8%A7%D8%B1%D8%B4%20%D8%AF%D9%82%D8%AA/README.md)

## نمودارها و رسانه‌ها
- [نمونه داده‌ها](outputs/figures/sample-dataset.png)
- [Loss](outputs/figures/training-loss.png)
- [Accuracy](outputs/figures/training-accuracy.png)
- [ماتریس درهم‌ریختگی](outputs/figures/test-confusion-matrix.png)
- [توزیع وزن‌ها](outputs/figures/weight-distribution.png)
- [ویدئوی آموزش](outputs/videos/training.mp4)
- [ویدئوی آزمون](outputs/videos/testing.mp4)
- [معماری و جریان اتصالات](docs/network-architecture.md)
- [داشبورد تعاملی](app/dashboard.py)

## ساختار هر درس
هر درس دارای `README.md`، `lesson.py`، `exercise.py`، `quiz.md` و `images/lesson-diagram.svg` است. دستور اجرای تمرین از ریشه همین فصل:
```bash
python "درس 01 - مربع یا دایره؟ تولید داده/exercise.py"
```

## آزمون خودکار
```bash
python -m pytest -q
```

## معیار تفسیر نتایج
Loss و Accuracy روند آموزش را نشان می‌دهند؛ معیار نهایی باید روی داده‌ای محاسبه شود که در آموزش استفاده نشده است. این پروژه یک محیط آموزشی برای اشکال ساده است و نباید معیار عملکرد یک سامانه واقعی با تصاویر پیچیده تلقی شود.
