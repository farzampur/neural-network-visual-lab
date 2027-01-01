# درس 05: جدا کردن اشکال

![تصویر آموزشی مرتبط](../outputs/figures/network-architecture.png)

## هدف درس
کادر محاطی هر کانتور امکان جداکردن یک شیء و آماده‌سازی آن را می‌دهد.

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
img=cv2.imread("sample.png"); m=cv2.imread("binary.png",0)
if img is None or m is None: raise FileNotFoundError("sample.png و binary.png لازم‌اند")
cs,_=cv2.findContours(m,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
for i,c in enumerate(cs):
 x,y,w,h=cv2.boundingRect(c)
 if w*h>100: cv2.imwrite(f"crop_{i}.png",img[y:y+h,x:x+w])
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
در این درس «جدا کردن اشکال» را با یک نمونه عملی بررسی کردی. نتیجه این مرحله، پایه‌ای برای فهم مرحله بعد و تکمیل پروژه پایانی است.
