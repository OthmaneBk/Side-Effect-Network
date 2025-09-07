import numpy as np
from random import randint
from sklearn.model_selection import train_test_split

train_samples = []
train_labels = []

def data():
    for i in range(50):
        # The ~5% of younger individuals who did experience side effects
        random_younger = randint(13, 64)
        train_samples.append(random_younger)
        train_labels.append(1) #patient had a side effect, otherwise...

        # The ~5% of older individuals who did not experience side effects
        random_older = randint(65, 100)
        train_samples.append(random_older)
        train_labels.append(0)

    for i in range(1000):
        # The ~95% of younger individuals who did not experience side effects
        random_younger = randint(13, 64)
        train_samples.append(random_younger)
        train_labels.append(0)

        # The ~95% of older individuals who did experience side effects
        random_older = randint(65, 100)
        train_samples.append(random_older)
        train_labels.append(1)
    
    return train_test_split(train_samples, train_labels, test_size=0.2, random_state=42)