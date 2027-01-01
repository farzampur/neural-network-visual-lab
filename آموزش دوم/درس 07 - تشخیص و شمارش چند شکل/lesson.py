# این خط کتابخانه OpenCV را وارد می‌کند.
import cv2
# این خط کتابخانه NumPy را وارد می‌کند.
import numpy as np
# این خط تصویر رنگی شامل دو شکل را می‌سازد.
image = np.zeros((300, 420, 3), dtype=np.uint8)
# این خط یک مربع سفید در تصویر رسم می‌کند.
cv2.rectangle(image, (35, 60), (145, 170), (255, 255, 255), -1)
# این خط یک دایره سفید در تصویر رسم می‌کند.
cv2.circle(image, (300, 115), 55, (255, 255, 255), -1)
# این خط تصویر رنگی را به خاکستری تبدیل می‌کند.
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
# این خط آستانه‌گذاری خودکار Otsu را اجرا می‌کند.
_, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
# این خط کانتورهای بیرونی را پیدا می‌کند.
contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
# این خط فقط کانتورهای با مساحت کافی را نگه می‌دارد.
large_shapes = [contour for contour in contours if cv2.contourArea(contour) > 300]
# این خط تعداد ناحیه‌های تشخیص داده‌شده را نمایش می‌دهد.
print("تعداد شکل‌های پیدا شده:", len(large_shapes))