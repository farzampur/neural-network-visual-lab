# تمرین: اجرای زنجیره کامل تشخیص
from src.train_model import train_and_save
from src.detect_shapes import detect_shapes, annotate_image
import cv2, numpy as np
model,history,score=train_and_save()
scene=np.zeros((240,360,3),dtype=np.uint8)
cv2.circle(scene,(90,120),42,(255,255,255),-1); cv2.rectangle(scene,(210,75),(290,165),(255,255,255),-1)
items=detect_shapes(scene,model=model,min_area=200)
cv2.imwrite("exercise-final-result.png",annotate_image(scene,items))
print("دقت آزمون:",score,"تشخیص‌ها:",[(x["label"],round(x["confidence"],2)) for x in items])