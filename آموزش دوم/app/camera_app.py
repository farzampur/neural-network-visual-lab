from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
import streamlit as st
from PIL import Image
from src.detect_shapes import load_model, detect_shapes, annotate_image

st.set_page_config(page_title="آموزش دوم | تشخیص اشکال با دوربین", layout="wide")
st.title("📷 آموزش دوم: تشخیص مربع و دایره در تصویر واقعی")
st.write("با دوربین گوشی عکس بگیرید یا یک تصویر از گالری انتخاب کنید. برنامه اشکال را پیدا می‌کند و دور آن‌ها کادر می‌کشد.")
model_path = Path("outputs/models/shapes_mlp.npz")
if not model_path.exists():
    st.error("مدل هنوز ساخته نشده است. ابتدا اسکریپت آموزش شبکه را اجرا کنید.")
    st.stop()
@st.cache_resource
def get_model():
    return load_model(str(model_path))
model = get_model()
camera = st.camera_input("گرفتن عکس با دوربین گوشی")
uploaded = st.file_uploader("یا انتخاب عکس از گالری", type=["jpg", "jpeg", "png"])
source = camera if camera is not None else uploaded
min_area = st.slider("حداقل اندازه شکل برای تشخیص", 100, 3000, 450, 50)
if source is not None:
    pil = Image.open(source).convert("RGB")
    rgb = np.asarray(pil)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    detections = detect_shapes(bgr, model=model, min_area=min_area)
    result = annotate_image(bgr, detections)
    st.image(cv2.cvtColor(result, cv2.COLOR_BGR2RGB), caption="نتیجه تشخیص", use_container_width=True)
    st.subheader(f"تعداد اشکال شناسایی‌شده: {len(detections)}")
    if detections:
        for i, item in enumerate(detections, 1):
            st.write(f'{i}. { "دایره" if item["label"] == "Circle" else "مربع" } — اطمینان: {item["confidence"]:.1%}')
    else:
        st.warning("شکلی پیدا نشد. نور مناسب، پس‌زمینه ساده و قرارگیری کامل اشکال در کادر را امتحان کنید.")
st.info("این نسخه برای آموزش و آزمایش اولیه است؛ هم‌پوشانی اشکال، سایه شدید و پس‌زمینه شلوغ ممکن است دقت تشخیص را کاهش دهد.")
