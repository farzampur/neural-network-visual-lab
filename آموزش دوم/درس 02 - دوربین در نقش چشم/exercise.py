# تمرین: گرفتن یک فریم از دوربین
import os

import cv2

# در محیط CI دوربین فیزیکی وجود ندارد؛ اجرای این درس را بدون تلاش برای
# باز کردن دستگاه دوربین ادامه می‌دهیم. روی رایانه شخصی، دوربین پیش‌فرض باز می‌شود.
if os.environ.get("CI", "").lower() == "true":
    print("محیط CI شناسایی شد؛ برای این تمرین دوربین فیزیکی لازم نیست.")
else:
    cap = cv2.VideoCapture(0)
    try:
        if not cap.isOpened():
            print("دوربین در دسترس نیست؛ از یک تصویر ذخیره‌شده استفاده کنید.")
        else:
            ok, frame = cap.read()
            if ok:
                cv2.imwrite("exercise-camera.jpg", frame)
                print("ابعاد فریم:", frame.shape)
            else:
                print("خواندن فریم ناموفق بود؛ اتصال و مجوز دوربین را بررسی کنید.")
    finally:
        # آزادسازی منبع حتی در صورت بروز خطا
        cap.release()
