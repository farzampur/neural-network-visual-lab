# درس 07: تشخیص و شمارش چند شکل

![تصویر آموزشی مرتبط](../outputs/figures/network-architecture.png)

## هدف درس
هر کانتور جداگانه پردازش می‌شود و تعداد شکل‌ها بر اساس خروجی طبقه‌بند به‌دست می‌آید.

## توضیح مفهومی
این تمرین بخشی از زنجیره بینایی ماشین است. از دریافت تصویر شروع می‌کنیم و به پیش‌پردازش، جداسازی ناحیه‌ها، طبقه‌بندی و ارزیابی می‌رسیم.

## نصب
```bash
python -m pip install opencv-python numpy
```

## کد پیشنهادی
کد زیر را در فایل `lesson.py` ذخیره و اجرا کن:

```python
import cv2
img=cv2.imread("scene.png")
if img is None: raise FileNotFoundError("scene.png")
g=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY); _,m=cv2.threshold(g,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
cs,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
print("large regions:",sum(cv2.contourArea(c)>300 for c in cs))
```

```bash
python lesson.py
```

## آزمایش دانش‌آموز
یک تصویر تازه جایگزین کن؛ نور، فاصله یا پس‌زمینه را تغییر بده و اثر آن را روی خروجی بررسی کن.

## چالش
1. یک مقدار ورودی یا پارامتر را تغییر بده.
2. نتیجه را دوباره اجرا و ثبت کن.
3. توضیح بده چرا خروجی تغییر کرده است.

## جمع‌بندی
در این درس «تشخیص و شمارش چند شکل» را با یک نمونه عملی بررسی کردی. نتیجه این مرحله، پایه‌ای برای فهم مرحله بعد و تکمیل پروژه پایانی است.
