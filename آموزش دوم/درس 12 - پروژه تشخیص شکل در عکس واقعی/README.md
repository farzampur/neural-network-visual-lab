# درس 12: پروژه تشخیص شکل در عکس واقعی

![معماری شبکه](../outputs/figures/network-architecture.png)

## هدف
ساخت زنجیره کامل دریافت تصویر، پیش‌پردازش، جداسازی شکل، طبقه‌بندی و نمایش نتیجه.

## توضیح ساده
در این پروژه، OpenCV نواحی احتمالی شکل را پیدا می‌کند و شبکه عصبی هر ناحیه را به مربع یا دایره طبقه‌بندی می‌کند. سپس کادر و امتیاز اطمینان روی تصویر نمایش داده می‌شود.

## نصب و اجرا
```bash
pip install -r requirements.txt
python -m src.generate_artifacts
streamlit run app/camera_app.py
```

## کد پیشنهادی
```python
import cv2
from src.detect_shapes import load_model, detect_shapes, annotate_image
img=cv2.imread("scene.png")
if img is None: raise FileNotFoundError("scene.png را در مسیر اجرا قرار بده")
model=load_model("outputs/models/shapes_mlp.npz")
items=detect_shapes(img,model=model)
cv2.imwrite("result.png",annotate_image(img,items))
print([(x["label"],round(x["confidence"],2)) for x in items])
```

## آزمایش دانش‌آموز
از چند شکل با اندازه، نور و پس‌زمینه متفاوت عکس بگیر و نتیجه را مقایسه کن.

## چالش و جمع‌بندی
یک نمونه ناموفق را پیدا کن و توضیح بده مشکل از نور، آستانه‌گذاری، کانتور یا طبقه‌بندی بوده است. این پروژه جمع‌بندی مسیر بینایی ماشین است.

## فایل‌های تکمیلی درس
- [تمرین اجرایی](exercise.py)
- [آزمون کوتاه و پاسخ پیشنهادی](quiz.md)
- [نمودار مفهومی اختصاصی](images/lesson-diagram.svg)

### اجرای تمرین
از پوشه اصلی «آموزش دوم» اجرا کن:
```bash
python "درس 12 - پروژه تشخیص شکل در عکس واقعی/exercise.py"
```
در تمرین‌های وابسته به `src`، اجرای دستور از پوشه اصلی فصل ضروری است. خروجی و معیارهای ارزیابی را با اجرای نمونه مقایسه کن.
