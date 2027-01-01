# تمرین: مشاهده یادگیری با اصلاح وزن
import numpy as np
# یک نورون را برای نزدیک شدن به هدف یک آموزش می‌دهیم.
w=.1; lr=.2
for epoch in range(8):
 p=1/(1+np.exp(-w))
 w-=lr*(p-1)
 print("دوره:",epoch+1,"پیش‌بینی:",round(float(p),3),"وزن:",round(float(w),3))