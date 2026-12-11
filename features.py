
import numpy as np
import cv2

from skimage.feature import (
    hog,
    local_binary_pattern,
    graycomatrix,
    graycoprops
)

from sklearn.cluster import MiniBatchKMeans

TAM = (128, 128)

def leer_imagen(ruta):
    bgr = cv2.imread(str(ruta), cv2.IMREAD_COLOR)

    if bgr is None:
        raise ValueError(f"Imagen ilegible: {ruta}")

    rgb = cv2.cvtColor(
        cv2.resize(bgr, TAM, interpolation=cv2.INTER_AREA),
        cv2.COLOR_BGR2RGB
    )

    gris = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    return rgb, gris


def extraer_rgb(rgb, bins=32):
  caracteristicas = []

  for canal in range(3):
      hist = cv2.calcHist(
          [rgb], [canal], None, [bins], [0, 256]
      )
      hist = hist.flatten()
      hist = hist / (hist.sum() + 1e-8)
      caracteristicas.extend(hist)

  return np.array(caracteristicas)


def extraer_hog(gris):
    caracteristicas, imagen_hog = hog(
        gris,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        visualize=True
    )

    return caracteristicas, imagen_hog


def extraer_hog_rapido(gris):
    return hog(
        gris,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        visualize=False
    )


def extraer_lbp(gris, P=8, R=1):
    lbp = local_binary_pattern(
        gris, P, R, method="uniform"
    )

    hist, _ = np.histogram(
        lbp.ravel(),
        bins=np.arange(0, P+3),
        range=(0, P+2)
    )

    hist = hist.astype(float)
    hist /= hist.sum() + 1e-8

    return hist, lbp


def extraer_glcm(gris):
    glcm = graycomatrix(
        gris,
        distances=[1, 2],
        angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
        levels=256,
        symmetric=True,
        normed=True
    )

    propiedades = [
        "contrast",
        "dissimilarity",
        "homogeneity",
        "energy",
        "correlation",
        "ASM"
    ]

    caracteristicas = []

    for prop in propiedades:
        valores = graycoprops(glcm, prop)
        caracteristicas.extend(valores.ravel())

    return np.array(caracteristicas)


def extraer_glcm_niveles(gris, niveles):

    gris_reducido = (
        gris.astype(np.uint16) * niveles // 256
    ).astype(np.uint8)

    glcm = graycomatrix(
        gris_reducido,
        distances=[1, 2],
        angles=[0, np.pi/4, np.pi/2, 3*np.pi/4],
        levels=niveles,
        symmetric=True,
        normed=True
    )

    caracteristicas = []

    for propiedad in [
        "contrast", "dissimilarity",
        "homogeneity", "energy",
        "correlation", "ASM"
    ]:
        caracteristicas.extend(
            graycoprops(glcm, propiedad).ravel()
        )

    return np.array(caracteristicas)


def extraer_glcm_rapido(gris):
    return extraer_glcm_niveles(gris, 128)


def extraer_sift(gris):
    sift = cv2.SIFT_create()
    puntos, descriptores = sift.detectAndCompute(gris, None)

    return puntos, descriptores


def extraer_bovw(gris, vocabulario):
    _, desc = extraer_sift(gris)
    k = vocabulario.n_clusters

    if desc is None:
        return np.zeros(k)

    palabras = vocabulario.predict(desc)

    hist = np.bincount(
        palabras, minlength=k
    ).astype(float)

    hist /= hist.sum() + 1e-8

    return hist


def extraer_caracteristicas(ruta, vocabulario):
    rgb, gris = leer_imagen(ruta)

    f_rgb = extraer_rgb(rgb)
    f_hog, _ = extraer_hog(gris)
    f_lbp, _ = extraer_lbp(gris)
    f_glcm = extraer_glcm(gris)
    f_bovw = extraer_bovw(gris, vocabulario)

    return np.concatenate([
        f_rgb, f_hog, f_lbp, f_glcm, f_bovw
    ])


def extraer_caracteristicas_rapido(ruta, vocabulario):
    rgb, gris = leer_imagen(ruta)

    return np.concatenate([
        extraer_rgb(rgb),
        extraer_hog_rapido(gris),
        extraer_lbp(gris)[0],
        extraer_glcm_rapido(gris),
        extraer_bovw(gris, vocabulario)
    ])


