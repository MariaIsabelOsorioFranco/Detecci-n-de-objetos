import streamlit as st
import io
import numpy as np
import pandas as pd
from PIL import Image
from ultralytics import YOLO

st.set_page_config(
    page_title="Detección Mágica",
    page_icon="🔮",
    layout="wide"
)

# Estilo Morado
st.markdown("""
<style>
.stApp { background-color: #f3e5f5; color: #4a148c; }
section[data-testid="stSidebar"] { background-color: #e1bee7; }
h1, h2, h3 { color: #7b1fa2 !important; }
div.stButton > button { background-color: #8e24aa !important; color: white !important; border-radius: 10px; }
.stDataFrame { background-color: #ffffff; border: 1px solid #ce93d8; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model():
    try:
        model = YOLO("yolov5su.pt")
        return model
    except Exception as e:
        st.error(f"❌ Error al cargar YOLOv5: {str(e)}")
        return None

st.title("🔮 Detección de Objetos Mágica")
st.markdown("Utiliza el poder de **YOLOv5** para detectar objetos en tiempo real.")

with st.spinner("Cargando modelo..."):
    model = load_model()

if model:
    with st.sidebar:
        st.title("⚙️ Parámetros")
        conf = st.slider("Confianza mínima", 0.0, 1.0, 0.25, 0.01)
        iou  = st.slider("Umbral IoU", 0.0, 1.0, 0.45, 0.01)
        max_d = st.number_input("Máximas detecciones", 10, 2000, 1000, 10)

    picture = st.camera_input("Capturar imagen")

    if picture:
        pil_img = Image.open(io.BytesIO(picture.getvalue())).convert("RGB")
        np_img  = np.array(pil_img)[..., ::-1] 

        with st.spinner("Detectando..."):
            results = model(np_img, conf=conf, iou=iou, max_det=int(max_d))

        result = results[0]
        boxes = result.boxes
        annotated_rgb = result.plot()[:, :, ::-1]

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Resultado")
            st.image(annotated_rgb, use_container_width=True)

        with col2:
            st.subheader("Lista de objetos")
            if boxes is not None and len(boxes) > 0:
                data = []
                for box in boxes:
                    cat = int(box.cls.item())
                    conf_val = float(box.conf.item())
                    data.append({"Categoría": model.names[cat], "Confianza": conf_val})
                
                df = pd.DataFrame(data)
                st.dataframe(df, use_container_width=True)
                st.bar_chart(df["Categoría"].value_counts())
            else:
                st.info("No se encontraron objetos.")
else:
    st.error("No se cargó el modelo.")

st.markdown("---")
st.caption("🔮 Aplicación desarrollada con estilo morado y detección inteligente.")
