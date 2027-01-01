# این خط کتابخانه OpenCV را وارد می‌کند.
import cv2
# این خط تصویر دودویی تولیدشده در درس قبل را می‌خواند.
mask = cv2.imread("binary.png", cv2.IMREAD_GRAYSCALE)
# این خط نبود فایل ورودی را بررسی می‌کند.
if mask is None:
    # این خط در صورت نبود فایل، پیام راهنما می‌دهد.
    raise FileNotFoundError("ابتدا درس ۰۳ را اجرا کنید تا binary.png ساخته شود.")
# این خط کانتورهای بیرونی تصویر را پیدا می‌کند.
contours, hierarchy = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
# این خط تعداد کانتورهای پیدا شده را نمایش می‌دهد.
print("تعداد کانتورها:", len(contours))
# این خط روی کانتورهای پیدا شده حرکت می‌کند.
for index, contour in enumerate(contours):
    # این خط مساحت هر کانتور را محاسبه می‌کند.
    area = cv2.contourArea(contour)
    # این خط شماره و مساحت کانتور را چاپ می‌کند.
    print("کانتور:", index + 1, "مساحت:", area)