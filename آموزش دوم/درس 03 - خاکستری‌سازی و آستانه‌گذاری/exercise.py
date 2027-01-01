# تمرین: خاکستری‌سازی و آستانه‌گذاری
import cv2, numpy as np
# یک دایره سفید روی پس‌زمینه سیاه می‌سازیم.
img=np.zeros((150,150,3),dtype=np.uint8); cv2.circle(img,(75,75),40,(255,255,255),-1)
gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
_,mask=cv2.threshold(gray,100,255,cv2.THRESH_BINARY)
cv2.imwrite("exercise-gray.png",gray); cv2.imwrite("exercise-mask.png",mask)
print("تعداد پیکسل‌های پیش‌زمینه:",int(np.count_nonzero(mask)))