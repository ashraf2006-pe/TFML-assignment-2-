# Dataset: Fashion-MNIST Dataset from Kaggle.

import os

import numpy as np
import pandas as pd

# ---------------------------------------------------------------
# where the data is
# ---------------------------------------------------------------
folder = os.path.dirname(os.path.abspath(__file__))
data_folder = os.path.join(folder, "archive")

train_file = os.path.join(data_folder, "fashion-mnist_train.csv")
test_file = os.path.join(data_folder, "fashion-mnist_test.csv")

class_names = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]


# ---------------------------------------------------------------
# loading and preparing the data
# ---------------------------------------------------------------
def read_csv_file(path):
    # first column is the label, the other 784 columns are the pixels of the images
    df = pd.read_csv(path)

    # remove empty rows and duplicated rows
    df = df.dropna()
    df = df.drop_duplicates()

    labels = df.iloc[:, 0].values.astype(int)
    images = df.iloc[:, 1:].values.astype(np.float32)  # already flat: (N, 784)
    return images, labels


def one_hot(labels, num_classes):
    # example: label 3 becomes [0, 0, 0, 1, 0, 0, 0, 0, 0, 0]
    result = np.zeros((labels.shape[0], num_classes))
    result[np.arange(labels.shape[0]), labels] = 1
    return result


def load_and_preprocess(seed=42, val_ratio=0.1):
    # returns the 3 splits and the number of classes
    # X shape = (N, 784), y shape = (N, 10)
    X_train_all, y_train_all = read_csv_file(train_file)
    X_test, y_test = read_csv_file(test_file)

    # pixels are from 0 to 255, so we scale them to be between 0 and 1
    X_train_all = X_train_all / 255.0
    X_test = X_test / 255.0

    # turn labels into one-hot vectors
    num_classes = 10
    y_train_all = one_hot(y_train_all, num_classes)
    y_test = one_hot(y_test, num_classes)

    # shuffle the training data first, then take 10% of it for validation
    rng = np.random.default_rng(seed)
    order = rng.permutation(X_train_all.shape[0])
    X_train_all = X_train_all[order]
    y_train_all = y_train_all[order]

    val_size = int(val_ratio * X_train_all.shape[0])

    X_val = X_train_all[:val_size]
    y_val = y_train_all[:val_size]
    X_train = X_train_all[val_size:]
    y_train = y_train_all[val_size:]

    return (X_train, y_train, X_val, y_val, X_test, y_test), num_classes


# ---------------------------------------------------------------
# activation functions
# (the derivatives take Z, not A, so Person 3 must use Z from the cache)
# ---------------------------------------------------------------
def sigmoid(z):
    z = np.clip(z, -500, 500)  # so exp doesn't overflow
    return 1 / (1 + np.exp(-z))


def sigmoid_derivative(z):
    s = sigmoid(z)
    return s * (1 - s)


def relu(z):
    return np.maximum(0, z)


def relu_derivative(z):
    # 1 where z is positive, 0 everywhere else
    return (z > 0).astype(float)


def softmax(z):
    # subtract the max of each row first, it doesn't change the result
    # but it stops the numbers from getting too big
    z = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(z)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


# ---------------------------------------------------------------
# loss function
# ---------------------------------------------------------------
def cross_entropy(y_true, y_pred):
    # we use cross entropy because it is a multi-class problem with softmax
    # the clip is just to avoid log(0)
    y_pred = np.clip(y_pred, 1e-12, 1 - 1e-12)
    return -np.mean(np.sum(y_true * np.log(y_pred), axis=1))


# ---------------------------------------------------------------
# quick test for my part only

if __name__ == "__main__":
    (X_train, y_train, X_val, y_val, X_test, y_test), num_classes = (
        load_and_preprocess()
    )

    print("train:", X_train.shape, y_train.shape)
    print("val:  ", X_val.shape, y_val.shape)
    print("test: ", X_test.shape, y_test.shape)
    print("classes:", num_classes)
    print("min and max of X:", X_train.min(), X_train.max())

    z = np.array([[1.0, -2.0, 3.0]])
    probs = softmax(z)
    print("sigmoid:", sigmoid(z))
    print("relu:", relu(z))
    print("softmax:", probs, "sum =", probs.sum())
    print("loss:", cross_entropy(np.array([[0, 0, 1]]), probs))
