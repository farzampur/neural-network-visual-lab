# تمرین: گرفتن یک فریم از دوربین
import cv2
# دوربین پیش‌فرض را باز می‌کنیم.
cap=cv2.VideoCapture(0)
if not cap.isOpened():
 print("دوربین در دسترس نیست؛ از یک تصویر ذخیره‌شده استفاده کنید.")
else:
 ok,frame=cap.read()
 if ok:
  cv2.imwrite("exercise-camera.jpg",frame); print("ابعاد فریم:",frame.shape)
 else: print("خواندن فریم ناموفق بود.")
 # منبع دوربین را آزاد می‌کنیم.
 cap.release()