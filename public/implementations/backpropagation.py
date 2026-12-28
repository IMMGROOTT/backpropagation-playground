"""Practical 02 — A multilayer neural network from scratch (NumPy)."""
import numpy as np

def sigmoid(z):
    return np.exp(-np.logaddexp(0, -z))

def train(epochs=5000, eta=1.0, seed=42):
    X = np.array([[0.,0.],[0.,1.],[1.,0.],[1.,1.]])
    y = np.array([[0.],[1.],[1.],[0.]])
    rng = np.random.default_rng(seed)
    w1 = rng.uniform(-np.sqrt(6/6), np.sqrt(6/6), (2,4))
    w2 = rng.uniform(-np.sqrt(6/5), np.sqrt(6/5), (4,1))
    b1 = np.zeros((1,4))
    b2 = np.zeros((1,1))
    history = []
    for epoch in range(epochs):
        # Explicit forward propagation.
        z1 = X @ w1 + b1
        a1 = sigmoid(z1)
        z2 = a1 @ w2 + b2
        pred = sigmoid(z2)
        # Stable binary cross-entropy from logits.
        loss = np.mean(np.logaddexp(0,z2)-y*z2)
        history.append(float(loss))
        # Chain rule: all gradients use the original weights.
        d2 = pred-y
        d1 = (d2 @ w2.T)*a1*(1-a1)
        dw2 = a1.T @ d2 / len(X)
        db2 = d2.mean(axis=0, keepdims=True)
        dw1 = X.T @ d1 / len(X)
        db1 = d1.mean(axis=0, keepdims=True)
        # Apply averaged gradient descent.
        w1 -= eta*dw1
        w2 -= eta*dw2
        b1 -= eta*db1
        b2 -= eta*db2
    pred = sigmoid(sigmoid(X @ w1 + b1) @ w2 + b2)
    final_logits = sigmoid(X @ w1 + b1) @ w2 + b2
    history.append(float(np.mean(np.logaddexp(0,final_logits)-y*final_logits)))
    classes = (pred>=.5).astype(int)
    print("Initial loss:", history[0], "Final loss:", history[-1])
    print("Probabilities:", pred.ravel())
    print("Predicted classes:", classes.ravel())
    print("Training accuracy:", np.mean(classes==y))
    return history, pred, classes

if __name__ == "__main__":
    train()
