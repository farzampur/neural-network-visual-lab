# تمرین: برش یک شکل از تصویر
import cv2, numpy as np
img=np.zeros((160,200,3),dtype=np.uint8); cv2.rectangle(img,(25,30),(90,125),(255,255,255),-1)
gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY); _,mask=cv2.threshold(gray,10,255,cv2.THRESH_BINARY)
contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
for i,c in enumerate(contours):
 x,y,w,h=cv2.boundingRect(c); crop=img[y:y+h,x:x+w]
 cv2.imwrite(f"exercise-crop-{i}.png",crop); print("ابعاد برش:",crop.shape)