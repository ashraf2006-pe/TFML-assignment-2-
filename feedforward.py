import numpy as np
from person1 import relu, sigmoid, softmax, load_and_preprocess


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


if __name__ == "__main__":
    (X_train, y_train, X_val, y_val, X_test, y_test), num_classes = load_and_preprocess()

    layer_sizes = [X_train.shape[1], 128, 64, num_classes]
    model = NeuralNetwork(layer_sizes, activation="relu", seed=42)

    print("Number of layers:", model.num_layers)
    for i in range(model.num_layers):
        print(f"Layer {i + 1}: W shape = {model.weights[i].shape}, b shape = {model.biases[i].shape}")

    sample_X = X_train[:5]
    probs, cache = model.forward(sample_X)

    print("\nOutput shape:", probs.shape)
    print("Row sums (should be ~1.0):", probs.sum(axis=1))
    print("Cached A count:", len(cache["A"]), "| Cached Z count:", len(cache["Z"]))
    for i in range(model.num_layers):
        print(f"Layer {i + 1} cache: Z shape = {cache['Z'][i].shape}, A shape = {cache['A'][i + 1].shape}")