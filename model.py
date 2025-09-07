import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Activation, Dense, Input
import os 
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

# Créer un modèle séquentiel simple
model = Sequential([
    #Dense = Layer
    Input(shape=(1,)),
    Dense(units=16, activation='relu'),
    Dense(units=32, activation='relu'),
    Dense(units=2, activation='softmax')
])

