# تمرین: مقایسه اثر وزن‌ها
import numpy as np
# ورودی ثابت را با سه مجموعه وزن متفاوت بررسی می‌کنیم.
x=np.array([1.,.5,.2])
weights=[np.ones(3),np.array([2.,-1.,.5]),np.array([-.5,.2,2.])]
for w in weights:
 print("وزن‌ها:",w,"امتیاز:",round(float(x@w),3))