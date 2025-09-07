from dummyData import data
import numpy as np
from random import shuffle
from sklearn.preprocessing import MinMaxScaler

X_train, X_test, y_train, y_test = data()

def toNumpy():
    # Convertir les listes en tableaux NumPy
    train_labels_np = np.array(y_train)
    train_samples_np = np.array(X_train)
    set_samples_np = np.array(X_test)


    # Créer une liste d'indices et les mélanger
    indices_train = list(range(len(train_labels_np)))
    shuffle(indices_train)

    indices_set = list(range(len(set_samples_np)))
    shuffle(indices_set)

    # Réorganiser les tableaux en fonction des indices mélangés
    train_samples_shuffled = train_samples_np[indices_train]
    train_labels_shuffled = train_labels_np[indices_train]
    
    set_samples_shuffled = set_samples_np[indices_set]

    return train_samples_shuffled, train_labels_shuffled, set_samples_shuffled, y_test



def ScalerMinMax(train_samples_shuffled, set_samples_shuffled):

    scaler = MinMaxScaler(feature_range=(0, 1)) #l'intervalle de minMaxScaler
    scaled_train_samples=scaler.fit_transform(train_samples_shuffled.reshape(-1, 1)) # on a 1D -> 2D comme [[1], [2], [3], [4], [5]]
    scaled_set_samples=scaler.fit_transform(set_samples_shuffled.reshape(-1, 1))
    return scaled_train_samples, scaled_set_samples