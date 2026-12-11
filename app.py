from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from inferencia import load_ml, predict_ml

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="FruitNet | Clasificador de frutas", page_icon="🍊")


@st.cache_resource
def modelo():
    return load_ml(ROOT)


def clasificar(contenido, bundle):
    # El módulo original lee una ruta. El directorio privado aísla cada carga.
    with TemporaryDirectory() as carpeta:
        ruta = Path(carpeta) / "foto"
        ruta.write_bytes(contenido)
        return predict_ml(ruta, bundle)


st.title("¿Qué fruta aparece en la foto?")
st.write("FruitNet reconoce manzana, plátano, guayaba, lima, naranja y granada. "
         "Elige una fotografía en la que se vea una sola fruta.")
foto = st.file_uploader("Cargar fotografía", type=["jpg", "jpeg", "jfif", "png", "webp"])
if foto is not None:
    contenido = foto.getvalue()
    try:
        bundle = modelo()
        prob = clasificar(contenido, bundle)
    except (ValueError, cv2.error):
        st.error("No se pudo leer la imagen. Prueba con otra fotografía JPG o PNG.")
    else:
        etiquetas = list(bundle["etiquetas"])
        i = int(np.argmax(prob))
        st.image(contenido, width=320)
        st.subheader(f"{etiquetas[i]} · {prob[i]:.1%}")
        st.caption("Probabilidad estimada por el modelo para la clase más probable.")
        tabla = pd.DataFrame({"Fruta": etiquetas, "Probabilidad (%)": 100 * prob})
        st.bar_chart(tabla, x="Fruta", y="Probabilidad (%)", color="#167159")
        st.dataframe(tabla, hide_index=True, column_config={
            "Probabilidad (%)": st.column_config.NumberColumn(format="%.1f")
        })
with st.expander("Acerca del proyecto"):
    st.write("Práctica Calificada 3 de Ciencia de Datos I. Un Random Forest de 200 árboles "
             "clasifica histogramas de color RGB de imágenes de 128 × 128 píxeles. "
             "Se entrenó con fotografías de FruitNet tomadas en India, de seis frutas "
             "comercializadas en el Perú. En 213 imágenes de prueba obtuvo 88.48 % de F1 macro.")
    st.write("El modelo siempre elige una de las seis clases, incluso si la foto muestra otro producto. "
             "El fondo y la iluminación pueden influir en la predicción.")
    st.markdown("[Fuente de las imágenes de entrenamiento: FruitNet](https://doi.org/10.17632/b6fftwbr2v.1)")
