import json
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

st.set_page_config(page_title="Cek Kematangan Melinjo")
st.title("Cek kematangan buah melinjo")

@st.cache_resource
def muat():
    return tf.keras.models.load_model("model_melinjo.keras"), json.load(open("kelas.json"))

model, kelas = muat()
file = st.file_uploader("Pilih foto melinjo", type=["jpg", "jpeg", "png"])
if file:
    img = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    st.image(img)
    x = tf.image.resize(np.array(img), (224, 224))[None]
    p = model.predict(x, verbose=0)[0]
    st.subheader(f"{kelas[p.argmax()]} ({p.max():.1%})")
    for nama, nilai in zip(kelas, p):
        st.progress(float(nilai), text=f"{nama}: {nilai:.1%}")
