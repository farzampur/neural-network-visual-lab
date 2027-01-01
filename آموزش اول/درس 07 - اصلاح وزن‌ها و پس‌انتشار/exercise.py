# تمرین: محاسبه یک گام گرادیان‌کاهشی
import numpy as np
# گرادیان خطای سیگموید را برای یک وزن ساده محاسبه می‌کنیم.
w=.5; x=1.; target=1.; lr=.1
p=1/(1+np.exp(-w*x)); gradient=(p-target)*x
print("گرادیان:",round(float(gradient),4))
print("وزن جدید:",round(float(w-lr*gradient),4))