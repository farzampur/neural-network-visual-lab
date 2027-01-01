# تمرین: مقایسه مقدار Loss
import numpy as np
# پاسخ درست و دو مجموعه احتمال را تعریف می‌کنیم.
y=np.array([0,1,1,0.]); good=np.array([.1,.9,.8,.2]); bad=np.array([.7,.4,.3,.8])
def bce(p):
 p=np.clip(p,1e-8,1-1e-8)
 return -np.mean(y*np.log(p)+(1-y)*np.log(1-p))
print("Loss مناسب:",round(float(bce(good)),4))
print("Loss نامناسب:",round(float(bce(bad)),4))