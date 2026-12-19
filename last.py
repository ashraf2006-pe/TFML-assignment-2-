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
#----------------------------------------------------------------



class NeuralNetwork:
    def __init__(self, layer_sizes, activation="relu", seed=42):
        self.layer_sizes = layer_sizes
        self.activation = activation.lower().strip()
        self.num_layers = len(layer_sizes) - 1
        self.weights = []
        self.biases = []

        if self.activation not in ("relu", "sigmoid"):
            raise ValueError("Activation must be 'relu' or 'sigmoid'.")

        rng = np.random.default_rng(seed)
        self._init_parameters(rng)

    def _init_parameters(self, rng):
        for i in range(self.num_layers):
            n_in = self.layer_sizes[i]
            n_out = self.layer_sizes[i + 1]

            if i == self.num_layers - 1:
                scale = np.sqrt(1.0 / n_in)
            elif self.activation == "relu":
                scale = np.sqrt(2.0 / n_in)
            else:
                scale = np.sqrt(1.0 / n_in)

            W = rng.normal(0.0, scale, size=(n_in, n_out))
            b = np.zeros((1, n_out))

            self.weights.append(W)
            self.biases.append(b)

    def forward(self, X):
        A = X
        cache = {
            "A": [X],
            "Z": []
        }

        for i in range(self.num_layers):
            Z = np.dot(A, self.weights[i]) + self.biases[i]

            if i == self.num_layers - 1:
                A = softmax(Z)
            elif self.activation == "relu":
                A = relu(Z)
            else:
                A = sigmoid(Z)

            cache["Z"].append(Z)
            cache["A"].append(A)

        return A, cache

#---------------------------------------------------------------------------


# Backpropagation
def backward(cache, y_true, weights, activation="relu"):

    L = len(weights)
    m = y_true.shape[0]
    grads = []
    A_output = cache["A"][L]
    dZ = (A_output - y_true) / m

    for l in reversed(range(L)):
        A_prev = cache["A"][l]
        dW = np.dot(A_prev.T, dZ)
        db = np.sum(dZ, axis=0, keepdims=True)

        grads.insert(0, {
            "dW": dW,
            "db": db
        })

        if l > 0:

            dA_prev = np.dot(dZ, weights[l].T)

            Z_prev = cache["Z"][l - 1]
            if activation == "relu":
                dZ = dA_prev * relu_derivative(Z_prev)

            elif activation == "sigmoid":
                dZ = dA_prev * sigmoid_derivative(Z_prev)

    return grads


def update_parameters(weights, biases, grads, learning_rate):

    for l in range(len(weights)):

        weights[l] -= learning_rate * grads[l]["dW"]

        biases[l] -= learning_rate * grads[l]["db"]

    return weights, biases

#-------------------------------------------------------

def get_user_input(input_size,num_classes):

    while True:
        try:
            num_hidden=int(input("Enter the number of hidden layers: ").strip())
            if num_hidden >=1:
                break
            print("Please enter Positive number greater than or equal one")
        except ValueError:
            print("invalid input: please Enter Number")

    hidden_sizes= []
    for i in range(1,num_hidden+1):
        while True:
                try:
                    neurons=int(input(f"Enter the number of neurons in layer {i}: ").strip())
                    if neurons >=1:
                        hidden_sizes.append(neurons)
                        break
                    print("Please enter Positive number greater than or equal one")
                except ValueError:
                    print("invalid input: please Enter Number")

    while True:
        activation = input("Enter hidden layers activation (relu or sigmoid): ").strip().lower()
        if activation in ("relu" , "sigmoid"):
            break
        print("invalid input: please Enter (relu or sigmoid)")

    layer_sizes= [input_size] + hidden_sizes+ [num_classes]

    return layer_sizes, activation




def compute_accuracy(y_true, y_pred_probs): # one hot encoded عشان منساش
    pred_classes = np.argmax(y_pred_probs, axis=1)
    true_classes = np.argmax(y_true, axis=1)
    return float(np.mean(pred_classes == true_classes))

def train(model, X_train, y_train, X_val, y_val, epochs, learning_rate, batch_size=64, seed=42):
    rng = np.random.default_rng(seed)
    num_samples= X_train.shape[0]

    for epoch in range(1, epochs + 1):
        order = rng.permutation(num_samples)
        X_shuffled = X_train[order]
        y_shuffled = y_train[order]
        for start in range(0,num_samples,batch_size):
            X_batch = X_shuffled[start : start + batch_size]
            y_batch = y_shuffled[start : start + batch_size]

            _, cache = model.forward(X_batch)
            grads = backward(cache, y_batch, model.weights, model.activation)
            update_parameters(model.weights, model.biases, grads, learning_rate)

    
        val_probs, _ = model.forward(X_val)
        val_loss = cross_entropy(y_val, val_probs)
        val_acc = compute_accuracy(y_val, val_probs)
    
        
        
        print(f"Epoch {epoch}/{epochs} - Val Loss: {val_loss:.4f} - Val Acc: {val_acc * 100:.2f}%")
    

def predict(model, sample):
    if sample.ndim == 1:
        sample = sample.reshape(1, -1)
    probs, _ = model.forward(sample)
    pred_index = np.argmax(probs[0])
    print("Predicted class:", class_names[pred_index])

#--------------------------------------

if __name__ == "__main__":
    (X_train, y_train, X_val, y_val, X_test, y_test), num_classes = load_and_preprocess()

    layer_sizes, activation = get_user_input(X_train.shape[1], num_classes)
    model = NeuralNetwork(layer_sizes, activation=activation, seed=42)

    epochs = 15
    learning_rate = 0.05 if activation == "relu" else 0.5
    train(model, X_train, y_train, X_val, y_val, epochs=epochs, learning_rate=learning_rate)

    test_probs, _ = model.forward(X_test)
    test_acc = compute_accuracy(y_test, test_probs)
    print(f"Test Accuracy: {test_acc * 100:.2f}%")

    predict(model, X_test[0])
