import numpy as np
def get_user_input(input_size,num_classes):

    while True:
        try:
            num_hidden=int(input("Enter the number of hidden layers: ")).strip()
            if num_hidden >=1:
                break
            print("Please enter Positive number greater than or equal one")
        except ValueError:
            print("invalid input: please Enter Number")

    hidden_sizes= []
    for i in range(1,num_hidden+1):
        while True:
                try:
                    neurons=int(input(f"Enter the number of neurons in layer {i}: ")).strip()
                    if neurons >=1:
                        hidden_sizes.append(neurons)
                        break
                    print("Please enter Positive number greater than or equal one")
                except ValueError:
                    print("invalid input: please Enter Number")

    while True:
        activation = input("Enter hidden layers activation (relu or sigmoid): ").strip().lower()
        if activation in ("relu" or "sigmoid"):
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
