# تمرین: شمارش چند کانتور
import cv2, numpy as np
mask=np.zeros((220,300),dtype=np.uint8)
cv2.circle(mask,(60,100),28,255,-1); cv2.rectangle(mask,(125,65),(185,135),255,-1); cv2.circle(mask,(245,100),25,255,-1)
contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
valid=[c for c in contours if cv2.contourArea(c)>100]
print("تعداد اشکال معتبر:",len(valid))