# تمرین: ساخت نمونه تصویری و شمارش پیکسل‌ها
import numpy as np
from PIL import Image, ImageDraw
# یک تصویر سیاه می‌سازیم و داخل آن دایره سفید رسم می‌کنیم.
im=Image.new("L",(32,32),0)
ImageDraw.Draw(im).ellipse((6,6,25,25),fill=255)
# تصویر را به آرایه عددی نرمال‌شده تبدیل می‌کنیم.
a=np.asarray(im,dtype=np.float32)/255
# خروجی را ذخیره و ابعاد و تعداد پیکسل‌های روشن را چاپ می‌کنیم.
im.save("exercise-shape.png")
print("ابعاد:",a.shape,"پیکسل روشن:",int(a.sum()))