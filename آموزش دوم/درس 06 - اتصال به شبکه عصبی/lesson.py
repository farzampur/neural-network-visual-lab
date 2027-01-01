# این خط کتابخانه OpenCV را وارد می‌کند.
import cv2
# این خط کتابخانه NumPy را وارد می‌کند.
import numpy as np
# این خط تصویر برش‌خورده درس قبل را می‌خواند.
image = cv2.imread("crop_0.png", cv2.IMREAD_GRAYSCALE)
# این خط وجود تصویر ورودی را بررسی می‌کند.
if image is None:
    # این خط در صورت نبود تصویر، راهنمای اجرای درس قبل را نمایش می‌دهد.
    raise FileNotFoundError("ابتدا درس ۰۵ را اجرا کنید تا crop_0.png ساخته شود.")
# این خط تصویر را به اندازه ثابت ۱۶ در ۱۶ تغییر اندازه می‌دهد.
resized = cv2.resize(image, (16, 16))
# این خط مقادیر پیکسل‌ها را به بازه صفر تا یک می‌برد.
normalized = resized.astype(np.float32) / 255.0
# این خط ماتریس تصویر را به بردار ۲۵۶ ویژگی تبدیل می‌کند.
feature_vector = normalized.reshape(1, -1)
# این خط شکل بردار ورودی را چاپ می‌کند.
print("ابعاد بردار ویژگی:", feature_vector.shape)
# این خط میانگین شدت تصویر را به‌عنوان یک ویژگی ساده نمایش می‌دهد.
print("میانگین شدت پیکسل:", float(feature_vector.mean()))