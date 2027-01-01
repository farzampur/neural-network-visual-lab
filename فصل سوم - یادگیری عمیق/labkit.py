from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE=Path(__file__).resolve().parent
OUT=BASE/"outputs"/"figures"
OUT.mkdir(parents=True,exist_ok=True)

def run(n):
    x=np.linspace(-4,4,200)
    fig,ax=plt.subplots(figsize=(7,4))
    if n==1:
        ax.plot(x,1/(1+np.exp(-x)),label="sigmoid")
        ax.plot(x,np.tanh(x),label="tanh")
        ax.plot(x,np.maximum(0,x),label="ReLU")
        ax.legend(); ax.set_title("Activation functions")
    elif n==2:
        a=np.arange(12).reshape(3,4)
        ax.imshow(a,cmap="viridis")
        for (i,j),v in np.ndenumerate(a): ax.text(j,i,str(v),ha="center",va="center")
        ax.set_title("Tensor shape: 3 x 4")
    elif n==3:
        sizes=[3,6,4,2]
        for k,size in enumerate(sizes):
            ys=np.linspace(.1,.9,size)
            ax.scatter(np.full(size,k),ys,s=90)
            if k:
                prev=np.linspace(.1,.9,sizes[k-1])
                for p in prev:
                    for y in ys: ax.plot([k-1,k],[p,y],alpha=.15)
        ax.set_title("Dense model architecture"); ax.axis("off")
    elif n==4:
        rng=np.random.default_rng(44)
        ax.imshow(rng.random((10,10)),cmap="gray"); ax.set_title("Example image tensor")
    elif n in (5,6):
        img=np.zeros((30,30)); img[7:23,10:20]=1
        kernel=np.array([[1,0,-1],[1,0,-1],[1,0,-1]])
        p=np.pad(img,1); out=np.zeros_like(img)
        for i in range(30):
            for j in range(30): out[i,j]=np.sum(p[i:i+3,j:j+3]*kernel)
        ax.imshow(out,cmap="coolwarm"); ax.set_title("Convolution feature map" if n==6 else "CNN filter response")
    elif n==7:
        e=np.arange(1,31); ax.plot(e,np.exp(-e/8)+.08,label="training")
        ax.plot(e,np.exp(-e/8)+.08+np.maximum(0,e-13)*.012,label="validation")
        ax.legend(); ax.set_title("Overfitting pattern")
    elif n==8:
        img=np.zeros((24,24)); img[5:19,9:15]=1
        ax.imshow(np.fliplr(np.rot90(img)),cmap="gray"); ax.set_title("Augmented sample")
    elif n==9:
        ax.barh(["Backbone 1","Backbone 2","Backbone 3","Classifier"],[1,1,1,1])
        ax.set_title("Transfer learning: freeze backbone, train head")
    elif n==10:
        cm=np.array([[42,8],[5,45]]); ax.imshow(cm,cmap="Blues")
        for (i,j),v in np.ndenumerate(cm): ax.text(j,i,str(v),ha="center",va="center")
        ax.set_title("Confusion matrix")
    elif n==11:
        xx,yy=np.meshgrid(x,x); z=np.exp(-((xx-.5)**2+(yy+.3)**2))*np.cos(3*xx)
        ax.imshow(z,extent=(-4,4,-4,4),origin="lower",cmap="magma"); ax.set_title("Illustrative sensitivity map")
    elif n==12:
        names=["Accuracy","Precision","Recall","F1"]; vals=[.91,.89,.93,.91]
        ax.bar(names,vals); ax.set_ylim(0,1); ax.set_title("Final CPU project metrics")
    else: raise ValueError("lesson number must be 1..12")
    fig.tight_layout(); path=OUT/f"lesson-{n:02d}.png"; fig.savefig(path,dpi=120); plt.close(fig)
    print(path)

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser(); p.add_argument("number",type=int); run(p.parse_args().number)
