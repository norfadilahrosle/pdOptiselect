# pso_bpnn.py
import numpy as np
import pandas as pd
import time
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils import shuffle
from sklearn.metrics import confusion_matrix


# ===========================
# PSO Helper functions
# ===========================
def relu_pso(x):
    return np.maximum(0, x)


def softmax_pso(x):
    e_x = np.exp(x - np.max(x, axis=1, keepdims=True))
    return e_x / e_x.sum(axis=1, keepdims=True)


def cross_entropy_pso(y_true, y_pred):
    eps = 1e-12
    y_pred = np.clip(y_pred, eps, 1.0 - eps)
    return -np.mean(np.sum(y_true * np.log(y_pred), axis=1))


def one_hot_encode_pso(labels, class_labels):
    try:
        encoder = OneHotEncoder(sparse_output=False)
    except TypeError:
        encoder = OneHotEncoder(sparse=False)

    labels_array = np.array(labels).reshape(-1, 1)
    encoder.fit(np.array(class_labels).reshape(-1, 1))
    return encoder.transform(labels_array)


def initialize_weights_pso(input_size, h1, h2, output_size):
    W1 = np.random.randn(input_size, h1) * np.sqrt(2 / input_size)
    b1 = np.zeros((1, h1))

    W2 = np.random.randn(h1, h2) * np.sqrt(2 / h1)
    b2 = np.zeros((1, h2))

    W3 = np.random.randn(h2, output_size) * np.sqrt(2 / h2)
    b3 = np.zeros((1, output_size))

    shapes = [(W1.shape, b1.shape), (W2.shape, b2.shape), (W3.shape, b3.shape)]

    w_vec = np.concatenate([
        W1.flatten(), b1.flatten(),
        W2.flatten(), b2.flatten(),
        W3.flatten(), b3.flatten()
    ])
    return w_vec, shapes


def unflatten_weights_pso(w_vec, shapes):
    W, b = [], []
    idx = 0

    for sW, sb in shapes:
        numW = np.prod(sW)
        W.append(w_vec[idx:idx + numW].reshape(sW))
        idx += numW

        numb = np.prod(sb)
        b.append(w_vec[idx:idx + numb].reshape(sb))
        idx += numb

    return W, b


def feedforward_pso(X, W, b):
    A1 = X
    A2 = relu_pso(A1 @ W[0] + b[0])
    A3 = relu_pso(A2 @ W[1] + b[1])
    Z4 = A3 @ W[2] + b[2]
    P = softmax_pso(Z4)
    return P


def pso_fitness(w_vec, shapes, X_train, y_train):
    W, b = unflatten_weights_pso(w_vec, shapes)
    y_pred = feedforward_pso(X_train, W, b)
    loss = cross_entropy_pso(y_train, y_pred)
    return loss


# ===========================
# Revised PSO main function
# ===========================
def run_pso_bpnn(data, max_epochs=100, batch_size=64, lr=0.001, sheet_name='sheet'):
    start_time = time.time()

    # ----- Load dataset -----
    if isinstance(data, pd.DataFrame):
        X = data.values
    else:
        if str(data).lower().endswith(".csv"):
            X = pd.read_csv(data).values
        else:
            X = pd.read_excel(data, sheet_name=sheet_name).values

    num_samples = X.shape[0]

    # ----- Define class labels -----
    class_labels = [
        'Internal Discharge with Air Void',
        'Internal Discharge with Water Void',
        'Internal Discharge with Metal Particle Void',
        'Surface Discharge'
    ]
    num_classes = len(class_labels)

    # ----- Create targets -----
    targets = []
    for i in range(num_samples):
        if i < num_samples // 4:
            targets.append(class_labels[0])
        elif i < num_samples // 2:
            targets.append(class_labels[1])
        elif i < 3 * num_samples // 4:
            targets.append(class_labels[2])
        else:
            targets.append(class_labels[3])

    # ----- Shuffle -----
    X, targets = shuffle(X, targets, random_state=42)
    Y = one_hot_encode_pso(targets, class_labels)

    # ----- Split -----
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, Y, test_size=0.3, stratify=Y, random_state=42
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
    )

    input_size = X_train.shape[1]
    output_size = y_train.shape[1]
    h1, h2 = 10, 8

    num_particles = 30
    max_iter = max_epochs
    wmax = 0.9
    wmin = 0.4
    c1 = 1.5
    c2 = 1.5
    vmax = 0.05

    # ----- Initialize swarm -----
    w_vec0, shapes = initialize_weights_pso(input_size, h1, h2, output_size)
    dim = len(w_vec0)

    swarm = []
    for _ in range(num_particles):
        pos = np.random.randn(dim) * 0.1
        vel = np.zeros(dim)
        swarm.append({
            'pos': pos,
            'vel': vel,
            'bestpos': pos.copy(),
            'bestfit': np.inf
        })

    gbest = swarm[0]['pos'].copy()
    gbest_fit = np.inf

    train_loss_history = []
    val_loss_history = []
    val_acc_history = []

    # ----- PSO loop -----
    for iteration in range(max_iter):
        inertia = wmax - ((wmax - wmin) * iteration / max_iter)

        for particle in swarm:
            fit = pso_fitness(particle['pos'], shapes, X_train, y_train)

            if fit < particle['bestfit']:
                particle['bestfit'] = fit
                particle['bestpos'] = particle['pos'].copy()

            if fit < gbest_fit:
                gbest_fit = fit
                gbest = particle['pos'].copy()

        for particle in swarm:
            r1 = np.random.rand()
            r2 = np.random.rand()

            particle['vel'] = (
                inertia * particle['vel']
                + c1 * r1 * (particle['bestpos'] - particle['pos'])
                + c2 * r2 * (gbest - particle['pos'])
            )

            particle['vel'] = np.clip(particle['vel'], -vmax, vmax)
            particle['pos'] += particle['vel']

        Wtemp, btemp = unflatten_weights_pso(gbest, shapes)

        train_probs = feedforward_pso(X_train, Wtemp, btemp)
        train_loss_history.append(cross_entropy_pso(y_train, train_probs))

        val_probs = feedforward_pso(X_val, Wtemp, btemp)
        val_loss_history.append(cross_entropy_pso(y_val, val_probs))

        pred_val = np.argmax(val_probs, axis=1)
        true_val = np.argmax(y_val, axis=1)
        val_acc_history.append(np.mean(pred_val == true_val))

    # ----- Final evaluation -----
    Wfinal, bfinal = unflatten_weights_pso(gbest, shapes)

    train_probs = feedforward_pso(X_train, Wfinal, bfinal)
    pred_train = np.argmax(train_probs, axis=1)
    true_train = np.argmax(y_train, axis=1)
    train_acc = np.mean(pred_train == true_train)

    val_probs = feedforward_pso(X_val, Wfinal, bfinal)
    pred_val = np.argmax(val_probs, axis=1)
    true_val = np.argmax(y_val, axis=1)
    val_acc = np.mean(pred_val == true_val)

    test_probs = feedforward_pso(X_test, Wfinal, bfinal)
    pred_test = np.argmax(test_probs, axis=1)
    true_test = np.argmax(y_test, axis=1)
    test_acc = np.mean(pred_test == true_test)

    conf_mat = confusion_matrix(true_test, pred_test)
    training_time = time.time() - start_time

    return {
        "optimizer": "PSO",
        "train_acc": train_acc,
        "val_acc": val_acc,
        "test_acc": test_acc,
        "train_loss": train_loss_history,
        "val_loss": val_loss_history,
        "val_accuracy": val_acc_history,
        "conf_mat": conf_mat,
        "training_time": training_time,
        "convergence_iter": int(np.argmax(val_acc_history) + 1)
    }



# ga_bpnn.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time

from sklearn.preprocessing import OneHotEncoder
from sklearn.utils import shuffle
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix


# --- Activation Functions ---
def relu(x):
    return np.maximum(0, x)


def softmax(z):
    exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


# --- One-Hot Encoding ---
def one_hot_encode(labels, class_labels):
    try:
        encoder = OneHotEncoder(sparse_output=False)
    except TypeError:
        encoder = OneHotEncoder(sparse=False)

    labels_array = np.array(labels).reshape(-1, 1)
    encoder.fit(np.array(class_labels).reshape(-1, 1))
    return encoder.transform(labels_array)


# --- Feedforward ---
def feedforward(X, W, b):
    A1 = X
    Z2 = A1 @ W[0] + b[0]
    A2 = relu(Z2)

    Z3 = A2 @ W[1] + b[1]
    A3 = relu(Z3)

    Z4 = A3 @ W[2] + b[2]
    A4 = softmax(Z4)

    cache = (A1, A2, A3, A4)
    return A4, cache


# --- GA Optimization Placeholder ---
def genetic_algorithm_optimization(X_train, Y_train, X_val, Y_val,
                                   input_size, hidden1, hidden2, output_size,
                                   population_size=50, generations=100,
                                   crossover_rate=0.7, mutation_rate=0.1,
                                   mutation_mag=0.06):
    """
    Placeholder GA optimizer.
    Currently returns initialized weights.
    Replace with real GA logic later if needed.
    """
    limit1 = np.sqrt(2 / input_size)
    W1 = np.random.uniform(-limit1, limit1, (input_size, hidden1))
    b1 = np.zeros((1, hidden1))

    limit2 = np.sqrt(2 / hidden1)
    W2 = np.random.uniform(-limit2, limit2, (hidden1, hidden2))
    b2 = np.zeros((1, hidden2))

    limit3 = np.sqrt(6 / (hidden2 + output_size))
    W3 = np.random.uniform(-limit3, limit3, (hidden2, output_size))
    b3 = np.zeros((1, output_size))

    return [W1, W2, W3], [b1, b2, b3]


# --- Revised Training Function ---
def run_ga_bpnn(data, max_epochs=1000, batch_size=64, lr=0.01, sheet_name='sheet'):
    start_time_total = time.time()

    # ----- Load dataset -----
    if isinstance(data, pd.DataFrame):
        X = data.values
    else:
        if str(data).lower().endswith(".csv"):
            X = pd.read_csv(data).values
        else:
            X = pd.read_excel(data, sheet_name=sheet_name).values

    num_samples = X.shape[0]

    # ----- Define class labels -----
    class_labels = [
        'Internal Discharge with Air Void',
        'Internal Discharge with Water Void',
        'Internal Discharge with Metal Particle Void',
        'Surface Discharge'
    ]
    num_classes = len(class_labels)

    # ----- Create targets -----
    # Assumes 4 classes are arranged in equal blocks
    targets = []
    for i in range(num_samples):
        if i < num_samples // 4:
            targets.append(class_labels[0])
        elif i < num_samples // 2:
            targets.append(class_labels[1])
        elif i < 3 * num_samples // 4:
            targets.append(class_labels[2])
        else:
            targets.append(class_labels[3])

    # ----- Shuffle dataset -----
    X, targets = shuffle(X, targets, random_state=42)

    # ----- One-hot encode -----
    Y = one_hot_encode(targets, class_labels)

    # ----- Split dataset -----
    X_train, X_temp, Y_train, Y_temp = train_test_split(
        X, Y, test_size=0.3, stratify=Y, random_state=42
    )
    X_val, X_test, Y_val, Y_test = train_test_split(
        X_temp, Y_temp, test_size=0.5, stratify=Y_temp, random_state=42
    )

    # ----- Network size -----
    input_size = X_train.shape[1]
    hidden1 = 100
    hidden2 = 100
    output_size = num_classes

    # ----- GA Optimization -----
    start_time_ga = time.time()
    W, b = genetic_algorithm_optimization(
        X_train, Y_train, X_val, Y_val,
        input_size, hidden1, hidden2, output_size
    )
    elapsed_time_ga = time.time() - start_time_ga

    # ----- Backpropagation Fine-tuning -----
    num_epochs = max_epochs
    learning_rate = lr
    momentum = 0.8
    lambda_reg = 0.001
    grad_clip = 0.6

    # Initialize velocities
    vW = [np.zeros_like(w) for w in W]
    vb = [np.zeros_like(bias) for bias in b]

    train_acc_history = []
    val_acc_history = []
    loss_history = []
    val_loss_history = []

    for epoch in range(num_epochs):
        # Forward pass
        A4, cache = feedforward(X_train, W, b)
        train_loss = -np.sum(Y_train * np.log(A4 + 1e-9)) / X_train.shape[0]
        loss_history.append(train_loss)

        # Backpropagation
        A1, A2, A3, A4 = cache

        dZ4 = A4 - Y_train
        dW3 = A3.T @ dZ4 / X_train.shape[0] + lambda_reg * W[2]
        db3 = np.sum(dZ4, axis=0, keepdims=True)

        dZ3 = (dZ4 @ W[2].T) * (A3 > 0)
        dW2 = A2.T @ dZ3 / X_train.shape[0] + lambda_reg * W[1]
        db2 = np.sum(dZ3, axis=0, keepdims=True)

        dZ2 = (dZ3 @ W[1].T) * (A2 > 0)
        dW1 = A1.T @ dZ2 / X_train.shape[0] + lambda_reg * W[0]
        db1 = np.sum(dZ2, axis=0, keepdims=True)

        # Gradient clipping
        grads = [dW1, dW2, dW3]
        for i, grad in enumerate(grads):
            norm = np.linalg.norm(grad, 'fro')
            if norm > grad_clip:
                grads[i] = grad / norm * grad_clip

        dW1, dW2, dW3 = grads

        # Update weights with momentum
        for i_layer, (dW, db_layer) in enumerate(zip([dW1, dW2, dW3], [db1, db2, db3])):
            vW[i_layer] = momentum * vW[i_layer] - learning_rate * dW
            vb[i_layer] = momentum * vb[i_layer] - learning_rate * db_layer
            W[i_layer] += vW[i_layer]
            b[i_layer] += vb[i_layer]

        # Training accuracy
        pred_train = np.argmax(feedforward(X_train, W, b)[0], axis=1)
        true_train = np.argmax(Y_train, axis=1)
        train_acc_history.append(np.mean(pred_train == true_train))

        # Validation accuracy + validation loss
        val_probs = feedforward(X_val, W, b)[0]
        pred_val = np.argmax(val_probs, axis=1)
        true_val = np.argmax(Y_val, axis=1)
        val_acc_history.append(np.mean(pred_val == true_val))

        val_loss = -np.sum(Y_val * np.log(val_probs + 1e-9)) / X_val.shape[0]
        val_loss_history.append(val_loss)

    # ----- Test evaluation -----
    test_probs = feedforward(X_test, W, b)[0]
    pred_test = np.argmax(test_probs, axis=1)
    true_test = np.argmax(Y_test, axis=1)
    test_acc = np.mean(pred_test == true_test)

    conf_mat = confusion_matrix(true_test, pred_test)

    total_time = time.time() - start_time_total



    return {
        'W': W,
        'b': b,
        'train_acc': train_acc_history[-1],
        'val_acc': val_acc_history[-1],
        'test_acc': test_acc,
        'train_loss': loss_history,
        'val_loss': val_loss_history,
        'val_accuracy': val_acc_history,
        'conf_mat': conf_mat,
        'ga_time': elapsed_time_ga,
        'total_time': total_time
    }

# rmsprop_bpnn.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils import shuffle
from sklearn.metrics import confusion_matrix


# --- RMSProp-specific helpers ---
def leaky_relu_rms(x, alpha=0.01):
    return np.where(x > 0, x, alpha * x)

def softmax_rms(z):
    exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)

def one_hot_encode_rms(labels, class_labels):
    try:
        encoder = OneHotEncoder(sparse_output=False)
    except TypeError:
        encoder = OneHotEncoder(sparse=False)

    labels_array = np.array(labels).reshape(-1, 1)
    encoder.fit(np.array(class_labels).reshape(-1, 1))
    return encoder.transform(labels_array)

def forward_rmsprop_model(X, W, b):
    A1 = leaky_relu_rms(X @ W[0] + b[0])
    A2 = leaky_relu_rms(A1 @ W[1] + b[1])
    Z3 = A2 @ W[2] + b[2]
    P = softmax_rms(Z3)
    return P, (A1, A2, Z3)

def evaluate_rmsprop_model(X, Y, W, b):
    P, _ = forward_rmsprop_model(X, W, b)
    pred = np.argmax(P, axis=1)
    true = np.argmax(Y, axis=1)
    loss = -np.mean(np.sum(Y * np.log(P + 1e-12), axis=1))
    acc = np.mean(pred == true)
    return acc, loss


# --- Revised RMSProp training ---
def run_rmsprop_bpnn(data, max_epochs=1000, batch_size=64, lr=0.001, sheet_name='sheet2'):
    start_time_total = time.time()

    # ----- Load dataset -----
    if isinstance(data, pd.DataFrame):
        inputs = data.values
    else:
        if str(data).lower().endswith(".csv"):
            inputs = pd.read_csv(data).values
        else:
            inputs = pd.read_excel(data, sheet_name=sheet_name).values

    num_samples = inputs.shape[0]

    # ----- Class labels -----
    class_labels = [
        'Internal Discharge with Air Void',
        'Internal Discharge with Water Void',
        'Internal Discharge with Metal Particle Void',
        'Surface Discharge'
    ]
    num_classes = len(class_labels)

    # ----- Create targets -----
    targets = []
    for i in range(num_samples):
        if i < num_samples // 4:
            targets.append(class_labels[0])
        elif i < num_samples // 2:
            targets.append(class_labels[1])
        elif i < 3 * num_samples // 4:
            targets.append(class_labels[2])
        else:
            targets.append(class_labels[3])

    # ----- Shuffle and encode -----
    inputs, targets = shuffle(inputs, targets, random_state=42)
    Y = one_hot_encode_rms(targets, class_labels)

    # ----- Train/Val/Test split -----
    X_train, X_temp, Y_train, Y_temp = train_test_split(
        inputs, Y, test_size=0.3, stratify=Y, random_state=42
    )
    X_val, X_test, Y_val, Y_test = train_test_split(
        X_temp, Y_temp, test_size=0.5, stratify=Y_temp, random_state=42
    )

    n_input = X_train.shape[1]
    n_hidden1 = 8
    n_hidden2 = 4
    n_output = num_classes

    # ----- Initialize weights -----
    rng = np.random.default_rng(42)
    W1 = rng.normal(0, 0.1, (n_input, n_hidden1))
    b1 = np.zeros((1, n_hidden1))
    W2 = rng.normal(0, 0.1, (n_hidden1, n_hidden2))
    b2 = np.zeros((1, n_hidden2))
    W3 = rng.normal(0, 0.1, (n_hidden2, n_output))
    b3 = np.zeros((1, n_output))

    # ----- Hyperparameters -----
    eta = lr
    eta_min = 1e-5
    decay_factor = 0.5
    rho = 0.9
    epsilon = 1e-8
    patience = 30
    drop1 = 0.2
    drop2 = 0.2
    lambda_reg = 1e-3
    max_grad = 5

    # RMSProp caches
    sW1 = np.zeros_like(W1)
    sb1 = np.zeros_like(b1)
    sW2 = np.zeros_like(W2)
    sb2 = np.zeros_like(b2)
    sW3 = np.zeros_like(W3)
    sb3 = np.zeros_like(b3)

    val_acc_history = []
    train_loss_history = []
    val_loss_history = []

    best_val_loss = np.inf
    no_improve = 0
    best_weights = [W1.copy(), b1.copy(), W2.copy(), b2.copy(), W3.copy(), b3.copy()]

    for epoch in range(max_epochs):
        idx = rng.permutation(X_train.shape[0])
        X_train = X_train[idx]
        Y_train = Y_train[idx]

        epoch_loss = 0.0
        batch_count = 0

        for i in range(0, X_train.shape[0], batch_size):
            Xb = X_train[i:i + batch_size]
            Yb = Y_train[i:i + batch_size]
            m = Xb.shape[0]

            # Forward
            Z1 = Xb @ W1 + b1
            A1 = leaky_relu_rms(Z1)
            mask1 = rng.random(A1.shape) > drop1
            A1 = A1 * mask1 / (1 - drop1)

            Z2 = A1 @ W2 + b2
            A2 = leaky_relu_rms(Z2)
            mask2 = rng.random(A2.shape) > drop2
            A2 = A2 * mask2 / (1 - drop2)

            Z3 = A2 @ W3 + b3
            P = softmax_rms(Z3)

            # Loss
            ce_loss = -np.mean(np.sum(Yb * np.log(P + 1e-12), axis=1))
            reg_loss = (lambda_reg / 2) * (np.sum(W1**2) + np.sum(W2**2) + np.sum(W3**2))
            loss = ce_loss + reg_loss
            epoch_loss += loss
            batch_count += 1

            # Backprop
            dZ3 = (P - Yb) / m
            dW3 = A2.T @ dZ3 + lambda_reg * W3
            db3 = np.sum(dZ3, axis=0, keepdims=True)

            dA2 = dZ3 @ W3.T
            dZ2 = dA2 * ((Z2 > 0) + 0.01 * (Z2 <= 0))
            dZ2 = dZ2 * mask2 / (1 - drop2)
            dW2 = A1.T @ dZ2 + lambda_reg * W2
            db2 = np.sum(dZ2, axis=0, keepdims=True)

            dA1 = dZ2 @ W2.T
            dZ1 = dA1 * ((Z1 > 0) + 0.01 * (Z1 <= 0))
            dZ1 = dZ1 * mask1 / (1 - drop1)
            dW1 = Xb.T @ dZ1 + lambda_reg * W1
            db1 = np.sum(dZ1, axis=0, keepdims=True)

            # Gradient clipping
            dW1 = np.clip(dW1, -max_grad, max_grad)
            dW2 = np.clip(dW2, -max_grad, max_grad)
            dW3 = np.clip(dW3, -max_grad, max_grad)
            db1 = np.clip(db1, -max_grad, max_grad)
            db2 = np.clip(db2, -max_grad, max_grad)
            db3 = np.clip(db3, -max_grad, max_grad)

            # RMSProp update
            sW1 = rho * sW1 + (1 - rho) * dW1**2
            sb1 = rho * sb1 + (1 - rho) * db1**2
            sW2 = rho * sW2 + (1 - rho) * dW2**2
            sb2 = rho * sb2 + (1 - rho) * db2**2
            sW3 = rho * sW3 + (1 - rho) * dW3**2
            sb3 = rho * sb3 + (1 - rho) * db3**2

            W1 -= eta * dW1 / (np.sqrt(sW1) + epsilon)
            b1 -= eta * db1 / (np.sqrt(sb1) + epsilon)
            W2 -= eta * dW2 / (np.sqrt(sW2) + epsilon)
            b2 -= eta * db2 / (np.sqrt(sb2) + epsilon)
            W3 -= eta * dW3 / (np.sqrt(sW3) + epsilon)
            b3 -= eta * db3 / (np.sqrt(sb3) + epsilon)

        # Per-epoch histories
        avg_train_loss = epoch_loss / max(batch_count, 1)
        train_loss_history.append(avg_train_loss)

        val_acc, val_loss = evaluate_rmsprop_model(X_val, Y_val, [W1, W2, W3], [b1, b2, b3])
        val_acc_history.append(val_acc)
        val_loss_history.append(val_loss)

        # Early stopping / LR decay
        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_weights = [W1.copy(), b1.copy(), W2.copy(), b2.copy(), W3.copy(), b3.copy()]
            no_improve = 0
        else:
            no_improve += 1

        if no_improve > patience:
            eta = max(eta * decay_factor, eta_min)
            no_improve = 0

        if eta <= eta_min:
            break

    # Final evaluation with best weights
    W_best = best_weights[::2]
    b_best = best_weights[1::2]

    train_acc, _ = evaluate_rmsprop_model(X_train, Y_train, W_best, b_best)
    val_acc, _ = evaluate_rmsprop_model(X_val, Y_val, W_best, b_best)
    test_acc, _ = evaluate_rmsprop_model(X_test, Y_test, W_best, b_best)

    test_probs, _ = forward_rmsprop_model(X_test, W_best, b_best)
    pred_test = np.argmax(test_probs, axis=1)
    true_test = np.argmax(Y_test, axis=1)
    conf_mat = confusion_matrix(true_test, pred_test)

    total_time = time.time() - start_time_total

    return {
        'W': W_best,
        'b': b_best,
        'train_loss': train_loss_history,
        'val_loss': val_loss_history,
        'val_accuracy': val_acc_history,
        'train_acc': train_acc,
        'val_acc': val_acc,
        'test_acc': test_acc,
        'conf_mat': conf_mat,
        'total_time': total_time
    }

# adam_bpnn.py
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils import shuffle
import matplotlib.pyplot as plt
import time


# --- Activation & Softmax ---
def relu(x):
    return np.maximum(0, x)


def softmax_custom(z):
    exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


# --- One-hot encoding ---
def one_hot_encode(labels, class_labels):
    try:
        encoder = OneHotEncoder(sparse_output=False)
    except TypeError:
        encoder = OneHotEncoder(sparse=False)

    labels_array = np.array(labels).reshape(-1, 1)
    encoder.fit(np.array(class_labels).reshape(-1, 1))
    return encoder.transform(labels_array)


# --- Initialize weights (He init for ReLU) ---
def initialize_weights(layer_shapes):
    w_vec = []
    for shape in layer_shapes:
        W = np.random.randn(shape[0], shape[1]) * np.sqrt(2 / shape[0])
        b = np.zeros((1, shape[1]))
        w_vec.extend(W.flatten())
        w_vec.extend(b.flatten())
    return np.array(w_vec)


# --- Unflatten weights ---
def unflatten_weights(w_vec, shapes):
    W = []
    b = []
    idx = 0
    for shape in shapes:
        in_dim, out_dim = shape
        W.append(w_vec[idx:idx + in_dim * out_dim].reshape(in_dim, out_dim))
        idx += in_dim * out_dim
        b.append(w_vec[idx:idx + out_dim].reshape(1, out_dim))
        idx += out_dim
    return W, b


# --- Forward & gradient computation ---
def compute_gradient_relu(w_vec, shapes, X, Y, dropout_rate):
    W, b = unflatten_weights(w_vec, shapes)
    m = X.shape[0]

    # Forward pass
    A1 = X
    Z2 = A1 @ W[0] + b[0];
    A2 = relu(Z2) * (np.random.rand(*Z2.shape) > dropout_rate)
    Z3 = A2 @ W[1] + b[1];
    A3 = relu(Z3) * (np.random.rand(*Z3.shape) > dropout_rate)
    Z4 = A3 @ W[2] + b[2];
    A4 = softmax_custom(Z4)

    # Backprop
    delta4 = (A4 - Y) / m
    dW3 = A3.T @ delta4;
    db3 = np.sum(delta4, axis=0, keepdims=True)
    delta3 = delta4 @ W[2].T * (A3 > 0)
    dW2 = A2.T @ delta3;
    db2 = np.sum(delta3, axis=0, keepdims=True)
    delta2 = delta3 @ W[1].T * (A2 > 0)
    dW1 = A1.T @ delta2;
    db1 = np.sum(delta2, axis=0, keepdims=True)

    # L2 regularization
    lambda_reg = 0.001
    dW1 += lambda_reg * W[0]
    dW2 += lambda_reg * W[1]
    dW3 += lambda_reg * W[2]

    grad = np.concatenate([dW1.flatten(), db1.flatten(),
                           dW2.flatten(), db2.flatten(),
                           dW3.flatten(), db3.flatten()])
    return grad


# --- Cross-entropy loss ---
def cross_entropy_loss_relu(w_vec, shapes, X, Y):
    W, b = unflatten_weights(w_vec, shapes)
    A2 = relu(X @ W[0] + b[0])
    A3 = relu(A2 @ W[1] + b[1])
    Z4 = A3 @ W[2] + b[2]
    probs = softmax_custom(Z4)
    loss = -np.mean(np.sum(Y * np.log(probs + 1e-12), axis=1))
    return loss


# --- Accuracy ---
def compute_accuracy(X, Y, W, b):
    A2 = relu(X @ W[0] + b[0])
    A3 = relu(A2 @ W[1] + b[1])
    Z4 = A3 @ W[2] + b[2]
    probs = softmax_custom(Z4)
    pred = np.argmax(probs, axis=1)
    truth = np.argmax(Y, axis=1)
    return np.mean(pred == truth)


# --- Adam BPNN training ---
def run_adam_bpnn(data, max_epochs=1000, batch_size=64, lr=0.001, sheet_name='sheet3'):
    start_time_total = time.time()

    # Load dataset
    if isinstance(data, pd.DataFrame):
        inputs = data.values
    else:
        inputs = pd.read_excel(data, sheet_name=sheet_name).values

    num_samples = inputs.shape[0]
    class_labels = ['Internal Discharge with Air Void',
                    'Internal Discharge with Water Void',
                    'Internal Discharge with Metal Particle Void',
                    'Surface Discharge']
    num_classes = len(class_labels)

    # Create targets
    targets = []
    for i in range(num_samples):
        if i < num_samples // 4:
            targets.append(class_labels[0])
        elif i < num_samples // 2:
            targets.append(class_labels[1])
        elif i < 3 * num_samples // 4:
            targets.append(class_labels[2])
        else:
            targets.append(class_labels[3])

    # Shuffle
    inputs, targets = shuffle(inputs, targets, random_state=42)
    Y = one_hot_encode(targets, class_labels)

    # Split train/val/test
    X_train, X_temp, Y_train, Y_temp = train_test_split(inputs, Y, test_size=0.3, stratify=Y, random_state=42)
    X_val, X_test, Y_val, Y_test = train_test_split(X_temp, Y_temp, test_size=0.5, stratify=Y_temp, random_state=42)

    # Network architecture
    layer_shapes = [(X_train.shape[1], 20), (20, 10), (10, num_classes)]
    w_vec = initialize_weights(layer_shapes)

    # Adam hyperparameters
    base_lr = lr
    beta1 = 0.9
    beta2 = 0.999
    epsilon = 1e-8
    dropout_rate = 0.1
    decay_rate = 0.995

    m = np.zeros_like(w_vec)
    v = np.zeros_like(w_vec)

    train_loss_history = []
    val_loss_history = []
    val_accuracy_history = []
    epoch_time = []

    for epoch in range(1, max_epochs + 1):
        t0 = time.time()

        idx = np.random.permutation(X_train.shape[0])
        X_train, Y_train = X_train[idx], Y_train[idx]

        grad = compute_gradient_relu(w_vec, layer_shapes, X_train, Y_train, dropout_rate)

        m = beta1 * m + (1 - beta1) * grad
        v = beta2 * v + (1 - beta2) * (grad ** 2)
        m_hat = m / (1 - beta1 ** epoch)
        v_hat = v / (1 - beta2 ** epoch)
        current_lr = base_lr * (decay_rate ** epoch)
        w_vec -= current_lr * m_hat / (np.sqrt(v_hat) + epsilon)

        train_loss_history.append(cross_entropy_loss_relu(w_vec, layer_shapes, X_train, Y_train))
        val_loss_history.append(cross_entropy_loss_relu(w_vec, layer_shapes, X_val, Y_val))

        Wopt, bopt = unflatten_weights(w_vec, layer_shapes)
        val_accuracy_history.append(compute_accuracy(X_val, Y_val, Wopt, bopt))
        epoch_time.append(time.time() - t0)

    Wopt, bopt = unflatten_weights(w_vec, layer_shapes)
    train_acc = compute_accuracy(X_train, Y_train, Wopt, bopt)
    val_acc = compute_accuracy(X_val, Y_val, Wopt, bopt)
    test_acc = compute_accuracy(X_test, Y_test, Wopt, bopt)
    total_time = time.time() - start_time_total

    conf_mat = confusion_matrix(np.argmax(Y_test, axis=1), np.argmax(
        softmax_custom(relu(relu(X_test @ Wopt[0] + bopt[0]) @ Wopt[1] + bopt[1]) @ Wopt[2] + bopt[2]), axis=1))

    return {
        'W': Wopt,
        'b': bopt,
        'train_loss': train_loss_history,
        'val_loss': val_loss_history,
        'val_accuracy': val_accuracy_history,
        'train_acc': train_acc,
        'val_acc': val_acc,
        'test_acc': test_acc,
        'conf_mat': conf_mat,
        'total_time': total_time
    }

# ============================================================
# STREAMLIT DASHBOARD: PD OPTIMIZER COMPARISON
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
from io import BytesIO


def download_matplotlib_figure(fig, filename):
       buffer = BytesIO()
       fig.savefig(buffer, format="png", dpi=300, bbox_inches="tight")
       buffer.seek(0)

       st.download_button(
       label=f"💾 Download {filename}",
       data=buffer,
       file_name=filename,
       mime="image/png"
       )
# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="PD Optimizer Dashboard",
    page_icon="📊",
    layout="wide"
)

# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}

.main-title {
    font-size: 32px;
    font-weight: 500;
    color: #1f4e79;
    margin-bottom: 0px;
}

.subtitle {
    font-size: 17px;
    color: #5f6c7b;
    margin-bottom: 25px;
}

.result-card {
    background-color: #ffffff;
    padding: 12px;
    border-radius: 12px;
    box-shadow: 0px 4px 14px rgba(0,0,0,0.08);
    border-left: 7px solid #1f77b4;
    text-align: center;
    min-height: 110px;
}

.result-title {
    font-size: 16px;
    font-weight: 700;
    color: #1f4e79;
}

.result-value {
    font-size: 22px;
    font-weight: 800;
    color: #2ca02c;
}

.small-text {
    font-size: 14px;
    color: #444444;
}
</style>
""", unsafe_allow_html=True)

# ============================================================
# LOGO + TITLE
# ============================================================

logo_col, title_col = st.columns([1.5, 5.5], vertical_alignment="center")

with logo_col:
    st.image("logo.png", width=200)

with title_col:
    st.markdown(
        """
        <div style="padding-top: 5px;">
            <div class="main-title"> PD-OptiSelect </div>
            <div class="subtitle"> Interactive comparison of GA, PSO, RMSProp and Adam optimizers using cross-entropy loss, validation accuracy, confusion matrix and class-wise F1-score </div>
        </div>
        """,
        unsafe_allow_html=True
    )
# ============================================================
# HELPER FUNCTION: CLASS-WISE METRICS FROM CONFUSION MATRIX
# ============================================================

def calculate_classwise_metrics(conf_mat, class_names):
    """
    Calculate class-wise precision, recall, and F1-score from confusion matrix.
    """

    precision_list = []
    recall_list = []
    f1_list = []

    for i in range(len(class_names)):
        TP = conf_mat[i, i]
        FP = np.sum(conf_mat[:, i]) - TP
        FN = np.sum(conf_mat[i, :]) - TP

        precision = TP / (TP + FP) if (TP + FP) != 0 else 0
        recall = TP / (TP + FN) if (TP + FN) != 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) != 0 else 0

        precision_list.append(precision)
        recall_list.append(recall)
        f1_list.append(f1)

    metrics_df = pd.DataFrame({
        "Class": class_names,
        "Precision": precision_list,
        "Recall": recall_list,
        "F1-Score": f1_list
    })

    return metrics_df


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.header("⚙️ Control Panel")

    uploaded_file = st.file_uploader(
        "Upload Dataset",
        type=["xlsx", "csv"]
    )

    selected_optimizers = st.multiselect(
        "Select Optimizers",
        ["GA", "PSO", "RMSProp", "Adam"],
        default=["GA"]
    )

    st.markdown("### Hyperparameters")

    max_epochs = st.number_input(
        "Max Epochs",
        min_value=50,
        max_value=5000,
        value=1000,
        step=50
    )

    batch_size = st.number_input(
        "Batch Size",
        min_value=16,
        max_value=256,
        value=64,
        step=16
    )

    learning_rate = st.number_input(
        "Learning Rate",
        min_value=0.00001,
        max_value=1.0,
        value=0.001,
        step=0.0001,
        format="%.5f"
    )

    run_button = st.button(
        "🚀 Run Training",
        use_container_width=True
    )

# ============================================================
# SAFE DATASET LOADING
# ============================================================

data = None   # IMPORTANT: create data first

if uploaded_file is None:
    st.info("📂 Please upload your Excel or CSV dataset from the sidebar.")
    st.stop()

try:
    file_name = uploaded_file.name.lower()

    if file_name.endswith(".xlsx"):
        data = pd.read_excel(uploaded_file)

    elif file_name.endswith(".csv"):
        data = pd.read_csv(uploaded_file)

    else:
        st.error("❌ Unsupported file format. Please upload only .xlsx or .csv file.")
        st.stop()

except Exception as e:
    st.error(f"❌ Error loading dataset: {e}")
    st.stop()

if data is None:
    st.error("❌ Dataset was not loaded properly.")
    st.stop()

if len(data) == 0:
    st.error("❌ Dataset was loaded, but it is empty.")
    st.stop()

st.success("✅ Dataset loaded successfully")
# ============================================================
# DATASET OVERVIEW
# ============================================================

st.markdown("## 📁 Dataset Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Samples", data.shape[0])

with col2:
    st.metric("Total Features", data.shape[1])

with col3:
    st.metric("Selected Optimizers", len(selected_optimizers))

with col4:
    st.metric("File Type", uploaded_file.name.split(".")[-1].upper())

with st.expander("📄 View Dataset Preview"):
    st.dataframe(data.head(), use_container_width=True)
#============================================================
# RUN TRAINING
# ============================================================

if run_button:

    if len(selected_optimizers) == 0:
        st.warning("⚠️ Please select at least one optimizer.")
        st.stop()

    all_results = {}

    st.markdown("## 🚀 Training Progress")

    progress_bar = st.progress(0)
    status_text = st.empty()

    for i, optimizer in enumerate(selected_optimizers):

        status_text.info(f"Training using {optimizer} optimizer...")

        start_time = time.time()

        try:
            if optimizer == "GA":
                results = run_ga_bpnn(
                    data,
                    max_epochs=max_epochs,
                    batch_size=batch_size,
                    lr=learning_rate
                )

            elif optimizer == "PSO":
                results = run_pso_bpnn(
                    data,
                    max_epochs=max_epochs,
                    batch_size=batch_size,
                    lr=learning_rate
                )

            elif optimizer == "RMSProp":
                results = run_rmsprop_bpnn(
                    data,
                    max_epochs=max_epochs,
                    batch_size=batch_size,
                    lr=learning_rate
                )

            elif optimizer == "Adam":
                results = run_adam_bpnn(
                    data,
                    max_epochs=max_epochs,
                    batch_size=batch_size,
                    lr=learning_rate
                )

            elapsed_time = time.time() - start_time
            results["elapsed_time"] = elapsed_time
            all_results[optimizer] = results

        except Exception as e:
            st.error(f"❌ Error while running {optimizer}: {e}")
            continue

        progress_bar.progress((i + 1) / len(selected_optimizers))

    status_text.success("✅ Training completed.")

    if len(all_results) == 0:
        st.error("No optimizer result was generated. Please check your dataset and training functions.")
        st.stop()

    # ========================================================
    # CLASS NAMES
    # ========================================================

    class_names = [
        "Air Void",
        "Water Void",
        "Metal Particle",
        "Surface"
    ]

    # ========================================================
    # RESULT SUMMARY CARDS
    # ========================================================

    st.markdown("## 📌 Result Summary")

    card_cols = st.columns(len(all_results))

    for col, (optimizer, results) in zip(card_cols, all_results.items()):
        with col:
            final_val_acc = results["val_acc"] * 100
            final_train_loss = results["train_loss"][-1]
            final_val_loss = results["val_loss"][-1]

            st.markdown(
                f"""
                <div class="result-card">
                    <div class="result-title">{optimizer}</div>
                    <br>
                    <div class="result-value">{final_val_acc:.2f}%</div>
                    <div class="small-text">Final Validation Accuracy</div>
                    <hr>
                    <div class="small-text"><b>Final Train Loss:</b> {final_train_loss:.4f}</div>
                    <div class="small-text"><b>Final Val Loss:</b> {final_val_loss:.4f}</div>
                    <div class="small-text"><b>Time:</b> {results['elapsed_time']:.2f} s</div>
                </div>
                """,
                unsafe_allow_html=True
            )

    # ========================================================
    # MAIN RESULT TABS
    # ========================================================

    tab1, tab2, tab3, tab4 = st.tabs([
        "📉 Cross Entropy Loss",
        "📈 Validation Accuracy",
        "🧩 Confusion Matrix",
        "🏷️ Class-wise F1-Score"
    ])

    # ========================================================
    # TAB 1: CROSS ENTROPY LOSS
    # ========================================================

    with tab1:
        st.markdown("## 📉 Cross Entropy Loss")
        st.write("This graph shows the training loss and validation loss for each selected optimizer.")

        fig_loss, ax_loss = plt.subplots(figsize=(11, 5))

        for optimizer, results in all_results.items():

            ax_loss.plot(
                results["train_loss"],
                label=f"{optimizer} Training Loss"
            )

            ax_loss.plot(
                results["val_loss"],
                linestyle="--",
                label=f"{optimizer} Validation Loss"
            )

        ax_loss.set_xlabel("Epoch / Iteration")
        ax_loss.set_ylabel("Cross Entropy Loss")
        ax_loss.set_title("Training and Validation Cross Entropy Loss")
        ax_loss.grid(True, linestyle="--", alpha=0.6)
        ax_loss.legend()

        st.pyplot(fig_loss)
        download_matplotlib_figure(fig_loss, "cross_entropy_loss.png")
    # ========================================================
    # TAB 2: VALIDATION ACCURACY
    # ========================================================

    with tab2:
        st.markdown("## 📈 Validation Accuracy")
        st.write("This graph shows the validation accuracy trend during training.")

        fig_acc, ax_acc = plt.subplots(figsize=(11, 5))

        for optimizer, results in all_results.items():

            ax_acc.plot(
                np.array(results["val_accuracy"]) * 100,
                label=f"{optimizer}"
            )

        ax_acc.set_xlabel("Epoch / Iteration")
        ax_acc.set_ylabel("Validation Accuracy (%)")
        ax_acc.set_title("Validation Accuracy")
        ax_acc.grid(True, linestyle="--", alpha=0.6)
        ax_acc.legend()

        st.pyplot(fig_acc)
        download_matplotlib_figure(fig_acc, "validation_accuracy.png")
    # ========================================================
    # TAB 3: CONFUSION MATRIX
    # ========================================================

    with tab3:
        st.markdown("## 🧩 Confusion Matrix")
        st.write("This confusion matrix shows the classification result for each class.")

        cm_cols = st.columns(2)

        for idx, (optimizer, results) in enumerate(all_results.items()):

            with cm_cols[idx % 2]:

                st.markdown(f"### {optimizer}")

                fig_cm, ax_cm = plt.subplots(figsize=(4.2, 3.5))

                sns.heatmap(
                    results["conf_mat"],
                    annot=True,
                    fmt="d",
                    cmap="Blues",
                    xticklabels=class_names,
                    yticklabels=class_names,
                    ax=ax_cm
                )

                ax_cm.set_xlabel("Predicted Class")
                ax_cm.set_ylabel("True Class")
                ax_cm.set_title(f"{optimizer} Confusion Matrix")

                plt.xticks(rotation=30, ha="right")
                plt.yticks(rotation=0)

                st.pyplot(fig_cm)
                download_matplotlib_figure(fig_cm, f"{optimizer}_confusion_matrix.png")
    # ========================================================
    # TAB 4: CLASS-WISE F1-SCORE BAR CHART
    # ========================================================

    with tab4:
        st.markdown("## 🏷️ Class-wise F1-Score")
        st.write("This bar chart shows the F1-score for each PD class.")

        for optimizer, results in all_results.items():

            st.markdown(f"### {optimizer}")

            metrics_df = calculate_classwise_metrics(
                results["conf_mat"],
                class_names
            )

            st.dataframe(
                metrics_df.style.format({
                    "Precision": "{:.3f}",
                    "Recall": "{:.3f}",
                    "F1-Score": "{:.3f}"
                }),
                use_container_width=True
            )

            fig_f1, ax_f1 = plt.subplots(figsize=(6.5, 3.5))

            ax_f1.bar(
                metrics_df["Class"],
                metrics_df["F1-Score"]
            )

            ax_f1.set_xlabel("PD Class")
            ax_f1.set_ylabel("F1-Score")
            ax_f1.set_title(f"{optimizer} Class-wise F1-Score")
            ax_f1.set_ylim(0, 1.05)
            ax_f1.grid(axis="y", linestyle="--", alpha=0.6)

            plt.xticks(rotation=25, ha="right")

            st.pyplot(fig_f1)
            download_matplotlib_figure(fig_f1, f"{optimizer}_classwise_f1_score.png")
else:
    st.warning("Please click **Run Training** from the sidebar after selecting the optimizer.")

