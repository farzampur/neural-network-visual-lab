# این خط کتابخانه محاسبات عددی را وارد می‌کند.
import numpy as np
# این خط داده‌های برچسب‌دار نمونه را ایجاد می‌کند؛ صفر مربع و یک دایره است.
labels = np.array([0, 1, 0, 1, 1, 0, 0, 1])
# این خط ویژگی ساده نسبت مساحت شکل به کل تصویر را برای نمونه‌ها می‌سازد.
features = np.array([0.72, 0.48, 0.69, 0.51, 0.47, 0.74, 0.70, 0.49])
# این خط وزن اولیه طبقه‌بند خطی را تعیین می‌کند.
weight = 0.0
# این خط بایاس اولیه را تعیین می‌کند.
bias = 0.0
# این خط نرخ یادگیری را مشخص می‌کند.
learning_rate = 0.8
# این خط صد مرحله آموزش را اجرا می‌کند.
for epoch in range(100):
    # این خط احتمال دایره بودن هر نمونه را محاسبه می‌کند.
    probabilities = 1 / (1 + np.exp(-(features * weight + bias)))
    # این خط گرادیان وزن را محاسبه می‌کند.
    weight_gradient = np.mean((probabilities - labels) * features)
    # این خط گرادیان بایاس را محاسبه می‌کند.
    bias_gradient = np.mean(probabilities - labels)
    # این خط وزن را اصلاح می‌کند.
    weight -= learning_rate * weight_gradient
    # این خط بایاس را اصلاح می‌کند.
    bias -= learning_rate * bias_gradient
# این خط احتمال‌های نهایی را محاسبه می‌کند.
final_probabilities = 1 / (1 + np.exp(-(features * weight + bias)))
# این خط احتمال‌ها را به برچسب صفر یا یک تبدیل می‌کند.
predictions = (final_probabilities >= 0.5).astype(int)
# این خط دقت مدل را محاسبه می‌کند.
accuracy = np.mean(predictions == labels)
# این خط وزن، بایاس و دقت نهایی را نمایش می‌دهد.
print("وزن:", weight, "بایاس:", bias, "دقت:", round(float(accuracy * 100), 2), "درصد")
# این خط احتمال و برچسب پیش‌بینی‌شده هر نمونه را چاپ می‌کند.
print("احتمال‌ها:", np.round(final_probabilities, 2), "پیش‌بینی‌ها:", predictions)