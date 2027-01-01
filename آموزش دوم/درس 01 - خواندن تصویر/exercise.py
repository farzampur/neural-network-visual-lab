# تمرین: ساخت تصویر و خواندن دوباره آن
import cv2, numpy as np
# یک تصویر رنگی نمونه می‌سازیم.
img=np.zeros((120,180,3),dtype=np.uint8); img[25:95,40:140]=(0,180,255)
# تصویر را ذخیره و با OpenCV می‌خوانیم.
cv2.imwrite("exercise-image.png",img); loaded=cv2.imread("exercise-image.png")
print("ابعاد تصویر:",loaded.shape,"نوع داده:",loaded.dtype)