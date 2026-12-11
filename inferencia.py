
from pathlib import Path
import cv2
import numpy as np
import joblib
import features


def load_ml(directory):
    return joblib.load(Path(directory)/'ml_final.joblib')


def load_cnn(directory):
    import tensorflow as tf
    return tf.keras.models.load_model(Path(directory)/'cnn_final.keras',compile=False)


def vector_ml(rgb,gray,bundle):
    rep=bundle['representacion']
    funcs={'RGB':lambda:features.extraer_rgb(rgb),'HOG':lambda:features.extraer_hog_rapido(gray),
           'LBP':lambda:features.extraer_lbp(gray)[0],'GLCM':lambda:features.extraer_glcm_rapido(gray),
           'SIFT-BoVW':lambda:features.extraer_bovw(gray,bundle['vocabulario'])}
    if rep=='Combinada': return np.concatenate([funcs[n]() for n in ['RGB','HOG','LBP','GLCM','SIFT-BoVW']]).astype(np.float32)
    return np.asarray(funcs[rep](),dtype=np.float32)


def predict_ml(path,bundle):
    rgb,gray=features.leer_imagen(path)
    v=vector_ml(rgb,gray,bundle)
    return bundle['modelo'].predict_proba(v.reshape(1,-1))[0]


def predict_cnn(path,model):
    rgb,_=features.leer_imagen(path)
    return model(np.expand_dims(rgb,axis=0),training=False).numpy()[0]
