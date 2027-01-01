# تمرین: ذخیره snapshot وزن‌ها
import numpy as np
# وزن‌ها را در چند مرحله ذخیره و چاپ می‌کنیم.
rng=np.random.default_rng(3); w=rng.normal(size=5); snapshots=[w.copy()]
for _ in range(4):
 w+=rng.normal(0,.15,size=5); snapshots.append(w.copy())
for step,values in enumerate(snapshots):
 print("مرحله",step,np.round(values,2))