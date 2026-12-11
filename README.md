# FruitNet · Clasificación de frutas

App de la PC3 de Ciencia de Datos I. Reconoce manzana, plátano, guayaba, lima, naranja y granada. Usa el Random Forest del equipo y el mismo módulo de inferencia de Colab. El modelo ya está entrenado.

## Ejecutar en una computadora

1. Descomprime el archivo en una carpeta. Usa Python 3.12 y abre la terminal en esa carpeta, donde está app.py.
2. Instala las dependencias y ejecuta Streamlit.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

3. Abre la dirección local que aparece en la terminal. Carga una fotografía JPG, JPEG, JFIF, PNG o WebP con una sola fruta. Se muestra la foto, la fruta predicha y las probabilidades de las seis clases.

## Publicar en Streamlit Community Cloud

Sube los archivos descomprimidos a un repositorio de GitHub elegido por tu equipo. Mantén app.py, el modelo y los otros archivos juntos. En Community Cloud crea una aplicación, selecciona ese repositorio, la rama correspondiente y app.py como archivo principal. En las opciones avanzadas selecciona Python 3.12. Despliega la app y comprueba el enlace desde una ventana privada subiendo una fotografía.

Guía oficial: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy

## Evidencia y alcance

En las 213 imágenes de prueba procesadas, las probabilidades de inferencia del paquete coinciden con las seis columnas de probabilidades del CSV de Colab. Las pruebas de interfaz cubrieron la carga de una foto válida y de un archivo ilegible. La selección del modelo se basa en F1 macro de prueba (88,48 %). Las imágenes de entrenamiento provienen de FruitNet, India. Toda entrada se clasifica dentro de las seis categorías conocidas.

Fuente del dataset: https://doi.org/10.17632/b6fftwbr2v.1
