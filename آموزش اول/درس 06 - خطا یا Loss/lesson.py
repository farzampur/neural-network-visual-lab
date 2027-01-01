# این خط کتابخانه محاسبات عددی را وارد می‌کند.
import numpy as np
# این خط برچسب‌های واقعی چهار نمونه را تعریف می‌کند.
targets = np.array([1, 1, 0, 0], dtype=float)
# این خط احتمال پیش‌بینی‌شده مدل برای همان نمونه‌ها را مشخص می‌کند.
predictions = np.array([0.9, 0.6, 0.3, 0.1])
# این خط عدد کوچکی برای جلوگیری از لگاریتم صفر تعیین می‌کند.
epsilon = 1e-8
# این خط خطای آنتروپی متقاطع دودویی را محاسبه می‌کند.
loss = -np.mean(targets * np.log(predictions + epsilon) + (1 - targets) * np.log(1 - predictions + epsilon))
# این خط مقدار خطای مدل را چاپ می‌کند.
print("مقدار خطا یا Loss:", loss)