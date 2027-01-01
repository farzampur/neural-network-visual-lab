# تمرین: رسم کادر محاطی
import cv2, numpy as np
img=np.zeros((160,220,3),dtype=np.uint8); cv2.circle(img,(110,80),38,(255,255,255),-1)
gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY); _,mask=cv2.threshold(gray,10,255,cv2.THRESH_BINARY)
contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
for c in contours:
 x,y,w,h=cv2.boundingRect(c); cv2.rectangle(img,(x,y),(x+w,y+h),(0,255,0),2)
cv2.imwrite("exercise-box.png",img); print("فایل exercise-box.png ذخیره شد.")