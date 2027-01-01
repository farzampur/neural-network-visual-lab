# تمرین: استخراج کانتورهای خارجی
import cv2, numpy as np
mask=np.zeros((180,180),dtype=np.uint8)
cv2.rectangle(mask,(20,25),(75,100),255,-1); cv2.circle(mask,(130,90),32,255,-1)
contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
print("تعداد کانتورها:",len(contours))
print("مساحت‌ها:",[round(cv2.contourArea(c),1) for c in contours])