# تمرین: محاسبه دقت و ماتریس درهم‌ریختگی
import numpy as np
# برچسب واقعی و پیش‌بینی‌شده را مقایسه می‌کنیم.
y=np.array([0,1,0,1,1,0]); pred=np.array([0,1,1,1,0,0])
cm=np.array([[np.sum((y==a)&(pred==b)) for b in (0,1)] for a in (0,1)])
print("Accuracy:",float(np.mean(y==pred)))
print("Confusion matrix:\n",cm)