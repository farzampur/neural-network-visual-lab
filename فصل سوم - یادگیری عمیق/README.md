# فصل سوم: یادگیری عمیق از مفاهیم تا پروژه

این فصل ادامه دو آموزش قبلی است و ۱۲ درس را از شبکه عمیق تا پروژه نهایی CPU پوشش می‌دهد.

| درس | موضوع | آزمایش |
|---|---|---|
| 01 | شبکه کم‌عمق و عمیق | توابع فعال‌سازی |
| 02 | تنسورها | ساخت و تغییر شکل آرایه |
| 03 | اولین مدل Keras | معماری Dense |
| 04 | طبقه‌بندی ارقام | نمونه داده تصویری |
| 05 | شبکه CNN | کانولوشن و فیلتر |
| 06 | Feature Maps | نقشه ویژگی |
| 07 | بیش‌برازش | خطای آموزش و اعتبارسنجی |
| 08 | افزایش داده | چرخش و وارونگی تصویر |
| 09 | انتقال یادگیری | لایه منجمد و قابل آموزش |
| 10 | ارزیابی مدل | ماتریس درهم‌ریختگی |
| 11 | توضیح‌پذیری | نقشه حساسیت |
| 12 | پروژه نهایی | گزارش معیارها |

## اجرا
از ریشه مخزن:
```bash
python -m pip install -r "فصل سوم - یادگیری عمیق/requirements.txt"
python "فصل سوم - یادگیری عمیق/run_all.py"
```

تمرین‌های اجرایی با NumPy و Matplotlib روی CPU اجرا می‌شوند و نمودارهای PNG در پوشه outputs/figures ذخیره می‌شوند. TensorFlow برای آزمایش‌های اصلی اجباری نیست.

## نمونه اختیاری Keras
```python
import tensorflow as tf
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(28, 28)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dense(10, activation="softmax"),
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.summary()
```

این فصل هیچ ویدئویی تولید نمی‌کند. تولید ویدئوها به مرحله ساخت APK موکول شده است.
