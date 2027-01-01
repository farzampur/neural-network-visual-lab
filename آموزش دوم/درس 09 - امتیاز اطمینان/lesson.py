# این خط کتابخانه NumPy را وارد می‌کند.
import numpy as np
# این خط احتمال دایره بودن پنج نمونه را به‌صورت فرضی تعریف می‌کند.
probabilities = np.array([0.92, 0.51, 0.18, 0.77, 0.49])
# این خط برچسب نهایی هر نمونه را با آستانه نیم تعیین می‌کند.
labels = np.where(probabilities >= 0.5, "دایره", "مربع")
# این خط اطمینان ساده را برابر فاصله احتمال از مرز نیم در نظر می‌گیرد.
confidence = np.maximum(probabilities, 1 - probabilities)
# این خط روی برچسب و اطمینان نمونه‌ها حرکت می‌کند.
for label, score in zip(labels, confidence):
    # این خط نتیجه هر نمونه را چاپ می‌کند.
    print("تشخیص:", label, "امتیاز اطمینان:", round(float(score), 2))