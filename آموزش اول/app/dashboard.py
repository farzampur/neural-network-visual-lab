from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
from src.data import make_dataset, load_image
from src.network import MLP

st.set_page_config(page_title="Neural Network Visual Lab", layout="wide")
st.title("🧠 Neural Network Visual Lab")
st.caption("آزمایشگاه تعاملی یادگیری شبکه عصبی برای تشخیص مربع و دایره")
with st.sidebar:
    st.header("تنظیمات آموزش")
    epochs=st.slider("تعداد Epoch",5,100,35,5)
    hidden=st.slider("تعداد نورون‌های لایه پنهان",4,64,24,4)
    lr=st.select_slider("نرخ یادگیری",options=[0.01,0.03,0.05,0.08,0.12,0.2,0.3],value=0.12)
    seed=st.number_input("Seed",min_value=0,max_value=9999,value=7)
    run=st.button("آموزش شبکه",type="primary",use_container_width=True)
if "trained" not in st.session_state: st.session_state.trained=False
if run or not st.session_state.trained:
    X,y=make_dataset(1000,seed=int(seed))
    rng=np.random.default_rng(int(seed)); ids=rng.permutation(len(X)); tr,te=ids[:800],ids[800:]
    model=MLP(hidden_dim=hidden,seed=int(seed))
    hist=model.train(X[tr],y[tr],epochs=epochs,lr=lr)
    st.session_state.update(model=model,X=X[te],y=y[te],hist=hist,trained=True)
model=st.session_state.model; X=st.session_state.X; y=st.session_state.y; hist=st.session_state.hist
c1,c2,c3=st.columns(3)
c1.metric("دقت آزمون",f"{model.accuracy(X,y):.1%}")
c2.metric("Loss نهایی",f"{hist['loss'][-1]:.4f}")
c3.metric("تعداد نمونه آزمون",len(y))
left,right=st.columns(2)
with left:
    st.subheader("روند یادگیری")
    fig,ax=plt.subplots(1,2,figsize=(9,3))
    ax[0].plot(hist["loss"]); ax[0].set(title="Loss",xlabel="Epoch"); ax[0].grid(alpha=.2)
    ax[1].plot(hist["accuracy"]); ax[1].set(title="Accuracy",xlabel="Epoch",ylim=(0,1.05)); ax[1].grid(alpha=.2)
    st.pyplot(fig); plt.close(fig)
with right:
    st.subheader("ساختار شبکه و وزن‌ها")
    fig,ax=plt.subplots(figsize=(8,3))
    ax.axis("off")
    layers=[(0.08,["Input"]),(0.5,[f"H{i+1}" for i in range(min(model.W2.shape[0],12))]),(0.92,["Output"])]
    for x0,labels in layers:
        ys=np.linspace(.12,.88,len(labels))
        for yy,label in zip(ys,labels):
            ax.scatter([x0],[yy],s=180,c="#4c78a8",zorder=3); ax.text(x0,yy-.07,label,ha="center",fontsize=7)
    for yy in np.linspace(.12,.88,12):
        for zz in np.linspace(.12,.88,min(model.W2.shape[0],12)):
            ax.plot([.08,.5],[yy,zz],color="gray",alpha=.08,lw=.5)
    for yy in np.linspace(.12,.88,min(model.W2.shape[0],12)):
        ax.plot([.5,.92],[yy,.5],color=("green" if model.W2[int(round(yy* (len(model.W2)-1)/.88))%len(model.W2),0]>=0 else "red"),alpha=.4,lw=1)
    ax.set_title("Input → Hidden → Output (نمای شماتیک)")
    st.pyplot(fig); plt.close(fig)
st.divider()
st.subheader("آزمون تصویر")
mode=st.radio("ورودی آزمون",["آپلود تصویر","ترسیم مربع یا دایره"],horizontal=True)
if mode=="آپلود تصویر":
    uploaded=st.file_uploader("تصویر را انتخاب کنید",type=["png","jpg","jpeg"])
    if uploaded:
        image=Image.open(uploaded).convert("L").resize((16,16))
        st.image(image,width=160)
        sample=np.asarray(image,dtype=np.float32).reshape(1,-1)/255
        p=float(model.predict_proba(sample)[0])
        st.success(f"پیش‌بینی: {'دایره' if p>=.5 else 'مربع'} | احتمال دایره: {p:.1%}")
else:
    shape=st.selectbox("شکل نمونه",["مربع","دایره"])
    if st.button("آزمون نمونه"):
        im=Image.new("L",(16,16),0); d=ImageDraw.Draw(im)
        if shape=="مربع": d.rectangle((3,3,12,12),fill=255)
        else: d.ellipse((3,3,12,12),fill=255)
        st.image(im.resize((160,160)),caption="نمونه ورودی")
        p=float(model.predict_proba(np.asarray(im,dtype=np.float32).reshape(1,-1)/255)[0])
        st.info(f"پیش‌بینی: {'دایره' if p>=.5 else 'مربع'} | احتمال دایره: {p:.1%}")
st.caption("این نسخه برای آموزش و نمایش الگوریتم است؛ داده‌ها مصنوعی‌اند و نتایج، معیار کاربرد واقعی نیستند.")
