# کتابخانه پردازش تصویر OpenCV را وارد می‌کنیم
import cv2
# کتابخانه محاسبات عددی را وارد می‌کنیم
import numpy as np
# یک تصویر سیاه رنگی برای آزمایش می‌سازیم
image = np.zeros((300, 440, 3), dtype=np.uint8)
# یک مربع سفید در سمت چپ تصویر رسم می‌کنیم
cv2.rectangle(image, (40, 65), (150, 175), (255, 255, 255), -1)
# یک دایره سفید در سمت راست تصویر رسم می‌کنیم
cv2.circle(image, (300, 120), 55, (255, 255, 255), -1)
# تصویر رنگی را به تصویر خاکستری تبدیل می‌کنیم
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
# با روش Otsu آستانه مناسب را به‌صورت خودکار پیدا می‌کنیم
_, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
# مرز بیرونی اجسام را از تصویر دودویی استخراج می‌کنیم
contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
# کانتورهای خیلی کوچک را حذف می‌کنیم تا نویز وارد تشخیص نشود
contours = [contour for contour in contours if cv2.contourArea(contour) > 300]
# یک کپی از تصویر اصلی برای ترسیم نتیجه می‌سازیم
result = image.copy()
# تمام شکل‌های پیدا شده را یکی‌یکی بررسی می‌کنیم
for contour in contours:
    # مختصات و اندازه کادر دور شکل را به دست می‌آوریم
    x, y, width, height = cv2.boundingRect(contour)
    # نسبت عرض به ارتفاع را برای یک حدس هندسی ساده محاسبه می‌کنیم
    ratio = width / max(height, 1)
    # اگر کادر تقریباً مربعی باشد شکل را مربع و در غیر این صورت دایره فرض می‌کنیم
    label = "Square" if 0.85 <= ratio <= 1.15 else "Circle"
    # کادر سبز دور شکل را روی تصویر رسم می‌کنیم
    cv2.rectangle(result, (x, y), (x + width, y + height), (0, 255, 0), 2)
    # نام شکل را بالای کادر می‌نویسیم
    cv2.putText(result, label, (x, max(y - 8, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
# تصویر نهایی علامت‌گذاری‌شده را در فایل ذخیره می‌کنیم
cv2.imwrite("shape_detection_result.png", result)
# تعداد شکل‌هایی را که پردازش شده‌اند چاپ می‌کنیم
print("تعداد شکل‌های پردازش‌شده:", len(contours))