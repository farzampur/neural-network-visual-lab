# این خط کتابخانه OpenCV را وارد می‌کند.
import cv2
# این خط تصویر رنگی نمونه را می‌خواند.
image = cv2.imread("sample.png")
# این خط تصویر دودویی را می‌خواند.
mask = cv2.imread("binary.png", cv2.IMREAD_GRAYSCALE)
# این خط وجود هر دو فایل ورودی را کنترل می‌کند.
if image is None or mask is None:
    # این خط در صورت نبود فایل‌ها راهنمای اجرای درس‌های قبلی را می‌دهد.
    raise FileNotFoundError("ابتدا درس‌های ۰۱ و ۰۳ را اجرا کنید.")
# این خط کانتورهای بیرونی را از ماسک استخراج می‌کند.
contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
# این خط شماره‌گذاری برش‌های خروجی را آغاز می‌کند.
saved_count = 0
# این خط کانتورهای پیدا شده را یکی‌یکی بررسی می‌کند.
for contour in contours:
    # این خط مختصات کادر دور کانتور را محاسبه می‌کند.
    x, y, width, height = cv2.boundingRect(contour)
    # این خط ناحیه‌های بسیار کوچک را کنار می‌گذارد.
    if width * height > 100:
        # این خط تصویر را به محدوده کادر برش می‌دهد.
        crop = image[y:y + height, x:x + width]
        # این خط برش را در فایلی جداگانه ذخیره می‌کند.
        cv2.imwrite(f"crop_{saved_count}.png", crop)
        # این خط شمارنده برش‌های ذخیره‌شده را افزایش می‌دهد.
        saved_count += 1
# این خط تعداد برش‌های ذخیره‌شده را اعلام می‌کند.
print("تعداد برش‌های ذخیره‌شده:", saved_count)