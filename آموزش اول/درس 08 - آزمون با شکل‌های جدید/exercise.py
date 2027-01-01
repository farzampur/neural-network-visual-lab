# تمرین: جداسازی داده آموزش و آزمون
import numpy as np
# شناسه نمونه‌ها را به صورت تصادفی مرتب و دو بخش می‌کنیم.
ids=np.random.default_rng(7).permutation(100)
train,test=ids[:80],ids[80:]
print("تعداد آموزش:",len(train),"تعداد آزمون:",len(test))
print("اشتراک دو مجموعه:",len(set(train)&set(test)))