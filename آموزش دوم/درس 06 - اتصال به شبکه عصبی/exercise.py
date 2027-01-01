# تمرین: اتصال برش به مدل شبکه عصبی
from src.train_model import train_and_save
from src.detect_shapes import prepare_crop
import cv2, numpy as np
# ابتدا مدل سبک را آموزش می‌دهیم تا وزن‌ها موجود باشند.
model,history,score=train_and_save()
crop=np.zeros((28,28),dtype=np.uint8); cv2.circle(crop,(14,14),10,255,-1)
x=prepare_crop(crop)
print("شکل ورودی:",x.shape,"احتمال دایره:",model.predict_proba(x),"دقت آزمون:",score)