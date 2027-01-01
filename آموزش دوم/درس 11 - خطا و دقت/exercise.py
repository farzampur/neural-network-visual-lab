# تمرین: آموزش و ارزیابی روی داده آزمون
from src.data import make_dataset
from src.network import MLP
import numpy as np
X,y=make_dataset(800,seed=51); ids=np.random.default_rng(51).permutation(len(X))
train,test=ids[:600],ids[600:]
model=MLP(seed=51); model.train(X[train],y[train],epochs=35)
pred=model.predict(X[test])
cm=np.array([[np.sum((y[test]==a)&(pred==b)) for b in (0,1)] for a in (0,1)])
print("دقت:",float(np.mean(pred==y[test]))); print("ماتریس درهم‌ریختگی:\n",cm)