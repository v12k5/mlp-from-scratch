import numpy as np
import pickle

class MLPFromScratch:
    def __init__(self, input_size, hidden_layers, output_size=1, learning_rate=0.001):
        self.layer_sizes = [input_size] + hidden_layers + [output_size]
        self.learning_rate = learning_rate
        self.weights = []
        self.biases = []

        # Improved Xavier/Glorot initialization for sigmoid
        np.random.seed(42)  # For reproducibility
        for i in range(len(self.layer_sizes) - 1):
            # Xavier initialization with smaller scale for stability
            fan_in, fan_out = self.layer_sizes[i], self.layer_sizes[i+1]
            limit = np.sqrt(6.0 / (fan_in + fan_out))
            weight = np.random.uniform(-limit, limit, (fan_in, fan_out))
            bias = np.zeros((1, fan_out))
            self.weights.append(weight)
            self.biases.append(bias)

    def sigmoid(self, z):
        # Clip z to prevent overflow/underflow
        z = np.clip(z, -250, 250)
        return 1.0 / (1.0 + np.exp(-z))

    def sigmoid_derivative(self, a):
        return a * (1 - a)

    def forward(self, X):
        activations = [X]
        zs = []
        for i, (W, b) in enumerate(zip(self.weights, self.biases)):
            z = np.dot(activations[-1], W) + b
            # Check for NaN/Inf in intermediate calculations
            if np.any(np.isnan(z)) or np.any(np.isinf(z)):
                print(f"Warning: NaN/Inf detected in layer {i} forward pass")
                z = np.nan_to_num(z, nan=0.0, posinf=1.0, neginf=-1.0)
            zs.append(z)
            a = self.sigmoid(z)
            activations.append(a)
        return activations, zs

    def compute_loss(self, y_true, y_pred):
        m = y_true.shape[0]
        # More aggressive clipping to prevent log(0)
        y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)
        
        # Check for NaN/Inf in predictions
        if np.any(np.isnan(y_pred)) or np.any(np.isinf(y_pred)):
            print("Warning: NaN/Inf detected in predictions")
            return np.inf
            
        loss = -(1/m) * np.sum(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
        
        # Check if loss is NaN/Inf
        if np.isnan(loss) or np.isinf(loss):
            print("Warning: NaN/Inf loss detected")
            return np.inf
            
        return loss

    def backward(self, activations, zs, y_true):
        grads_W, grads_b = [], []
        m = y_true.shape[0]

        # Output layer gradient
        delta = activations[-1] - y_true
        
        for l in range(len(self.layer_sizes) - 2, -1, -1):
            # Compute gradients
            dW = np.dot(activations[l].T, delta) / m
            db = np.sum(delta, axis=0, keepdims=True) / m
            
            # Check for NaN/Inf in gradients
            if np.any(np.isnan(dW)) or np.any(np.isinf(dW)):
                print(f"Warning: NaN/Inf in weight gradients at layer {l}")
                dW = np.nan_to_num(dW, nan=0.0, posinf=1.0, neginf=-1.0)
            if np.any(np.isnan(db)) or np.any(np.isinf(db)):
                print(f"Warning: NaN/Inf in bias gradients at layer {l}")
                db = np.nan_to_num(db, nan=0.0, posinf=1.0, neginf=-1.0)
            
            # Gradient clipping for stability
            dW = np.clip(dW, -1.0, 1.0)
            db = np.clip(db, -1.0, 1.0)
            
            grads_W.insert(0, dW)
            grads_b.insert(0, db)

            # Compute delta for next layer (if not input layer)
            if l > 0:
                delta = np.dot(delta, self.weights[l].T) * self.sigmoid_derivative(activations[l])
                # Clip delta to prevent explosion
                delta = np.clip(delta, -10.0, 10.0)

        return grads_W, grads_b

    def update_params(self, grads_W, grads_b):
        for i in range(len(self.weights)):
            self.weights[i] -= self.learning_rate * grads_W[i]
            self.biases[i] -= self.learning_rate * grads_b[i]

    def fit(self, X, y, epochs=100, batch_size=32):
        history = []
        
        # Data preprocessing check
        if np.any(np.isnan(X)) or np.any(np.isinf(X)):
            print("Warning: NaN/Inf detected in input data")
            X = np.nan_to_num(X, nan=0.0, posinf=1.0, neginf=-1.0)
        if np.any(np.isnan(y)) or np.any(np.isinf(y)):
            print("Warning: NaN/Inf detected in target data")
            y = np.nan_to_num(y, nan=0.0, posinf=1.0, neginf=-1.0)
        
        for epoch in range(epochs):
            # Shuffle data
            idx = np.arange(X.shape[0])
            np.random.shuffle(idx)
            X_shuffled, y_shuffled = X[idx], y[idx]

            # Mini-batch training
            for i in range(0, X.shape[0], batch_size):
                X_batch = X_shuffled[i:i+batch_size]
                y_batch = y_shuffled[i:i+batch_size].reshape(-1, 1)

                # Forward pass
                activations, zs = self.forward(X_batch)
                
                # Check for NaN in forward pass
                if np.any(np.isnan(activations[-1])):
                    print(f"NaN detected in forward pass at epoch {epoch}")
                    return history

                # Backward pass
                grads_W, grads_b = self.backward(activations, zs, y_batch)
                
                # Update parameters
                self.update_params(grads_W, grads_b)

            # Compute and log loss every 10 epochs
            if epoch % 10 == 0 or epoch == epochs-1:
                y_pred = self.predict_proba(X)
                loss = self.compute_loss(y.reshape(-1, 1), y_pred)
                history.append(loss)
                
                if np.isnan(loss) or np.isinf(loss):
                    print(f"Training stopped at epoch {epoch} due to NaN/Inf loss")
                    break
                    
                print(f"Epoch {epoch}/{epochs} - Loss: {loss:.4f}")

        return history

    def predict_proba(self, X):
        activations, _ = self.forward(X)
        return activations[-1]

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)

    def save(self, filename):
        with open(filename, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(filename):
        with open(filename, "rb") as f:
            return pickle.load(f)

    def load_model(self, filename):
        """Instance method to load model parameters"""
        loaded_model = self.load(filename)
        self.weights = loaded_model.weights
        self.biases = loaded_model.biases
        self.layer_sizes = loaded_model.layer_sizes
        self.learning_rate = loaded_model.learning_rate


# Helper function for train.py
def train_and_save_model(X_train, y_train, hidden_layers, learning_rate, epochs, batch_size, filename):
    model = MLPFromScratch(input_size=X_train.shape[1],
                           hidden_layers=hidden_layers,
                           output_size=1,
                           learning_rate=learning_rate)

    model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size)
    model.save(filename)
    print(f"✅ Model saved as {filename}")
    return filename