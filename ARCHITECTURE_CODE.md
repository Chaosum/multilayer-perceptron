# Architecture du Code - Guide Technique

## Vue d'Ensemble

```
multilayer-perceptron/
│
├── src/                          # Code principal
│   ├── model/                    # Composants du réseau
│   │   ├── activations.py        # Fonctions d'activation
│   │   ├── layer.py              # Dense layer (couche)
│   │   ├── network.py            # Neural network (réseau)
│   │   └── __init__.py
│   │
│   ├── training/                 # Entraînement
│   │   ├── losses.py             # Loss functions
│   │   ├── trainer.py            # Trainer (boucle entraînement)
│   │   └── __init__.py
│   │
│   ├── utils/                    # Utilitaires
│   │   ├── data_loader.py        # Chargement données
│   │   ├── visualization.py      # Visualisation
│   │   └── __init__.py
│   │
│   └── main.py                   # CLI entry point
│
├── mlp.py                        # Point d'entrée
├── test_imports.py               # Tests
└── data/ & saved_models/         # Données et modèles
```

---

## Module: `model/activations.py`

### Classes

#### `Activation` (Base Class)

```python
class Activation:
    """Classe abstraite pour fonctions d'activation"""
    
    def forward(self, z):
        """Passage avant: applique l'activation"""
        raise NotImplementedError
    
    def backward(self, dA):
        """Passage arrière: calcule le gradient"""
        raise NotImplementedError
    
    def get_name(self):
        """Retourne le nom de l'activation"""
        raise NotImplementedError
```

#### `Sigmoid`

```python
class Sigmoid(Activation):
    """σ(z) = 1 / (1 + e^-z)"""
    
    def forward(self, z):
        # Clipping pour éviter overflow
        self.output = 1 / (1 + np.exp(-np.clip(z, -500, 500)))
        return self.output
    
    def backward(self, dA):
        # Dérivée: σ'(z) = σ(z) * (1 - σ(z))
        return dA * self.output * (1 - self.output)
```

Utilisation:

```python
from src.model.activations import Sigmoid

activation = Sigmoid()
z = np.array([0.5, 1.0, 1.5])
output = activation.forward(z)        # [0.622, 0.731, 0.818]

# Backward
dA = np.ones_like(output)
gradient = activation.backward(dA)    # [0.235, 0.197, 0.150]
```

#### `ReLU`

```python
class ReLU(Activation):
    """f(z) = max(0, z)"""
    
    def forward(self, z):
        self.z = z
        return np.maximum(0, z)
    
    def backward(self, dA):
        # Dérivée: 1 si z > 0, sinon 0
        return dA * (self.z > 0)
```

Utilisation:

```python
relu = ReLU()
z = np.array([-1.0, 0.5, 2.0])
output = relu.forward(z)         # [0, 0.5, 2.0]

dA = np.ones(3)
gradient = relu.backward(dA)     # [0, 1, 1]
```

#### `Softmax`

```python
class Softmax(Activation):
    """softmax(z_i) = e^(z_i) / Σ(e^(z_j))"""
    
    def forward(self, z):
        # Stabilité numérique: soustraire le max
        z_shifted = z - np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(z_shifted)
        self.output = exp_z / np.sum(exp_z, axis=1, keepdims=True)
        return self.output
```

Utilisation:

```python
softmax = Softmax()
z = np.array([[1.0, 2.0, 0.5]])
probs = softmax.forward(z)  # [[0.21, 0.58, 0.21]]
```

### Fonction Helper

```python
def get_activation(name):
    """Factory pour créer activations par nom"""
    return activations[name.lower()]()

# Utilisation
act = get_activation('relu')       # ReLU()
act = get_activation('sigmoid')    # Sigmoid()
```

---

## Module: `model/layer.py`

### Classe `DenseLayer`

```python
class DenseLayer:
    """Couche Dense (fully connected)"""
    
    def __init__(self, input_size, output_size, 
                 activation='sigmoid', 
                 weights_initializer='random_normal'):
        """
        Initialise une couche
        
        Input:
            input_size: Nombre de neurones entrants
            output_size: Nombre de neurones sortants
            activation: Nom activation ('sigmoid', 'relu', etc)
            weights_initializer: Initialisation poids
        """
```

#### Initialisation des Poids

```python
def _initialize_weights(self):
    """Trois méthodes disponibles"""
    
    if initializer == 'random_normal':
        # Petit aléatoire
        self.W = np.random.randn(input_sz, output_sz) * 0.01
    
    elif initializer == 'he_uniform':
        # Pour ReLU: variance plus grande
        limit = np.sqrt(6 / input_sz)
        self.W = np.random.uniform(-limit, limit, shape)
    
    elif initializer == 'xavier_uniform':
        # Pour Sigmoid/Tanh: variance moyenne
        limit = np.sqrt(6 / (input_sz + output_sz))
        self.W = np.random.uniform(-limit, limit, shape)
    
    self.b = np.zeros((1, output_sz))
```

#### Forward Pass

```python
def forward(self, A_prev):
    """
    Passage avant
    
    Input: A_prev de shape (batch_size, input_size)
    Output: A de shape (batch_size, output_size)
    
    Calculs:
        Z = A_prev @ W + b
        A = activation(Z)
    """
    self.A_prev = A_prev  # Cache pour backward
    
    self.z = np.dot(A_prev, self.W) + self.b
    A = self.activation.forward(self.z)
    
    return A
```

Exemple:

```python
from src.model.layer import DenseLayer

# Créer une couche: 30 inputs → 24 outputs
layer = DenseLayer(input_size=30, output_size=24, 
                   activation='relu')

# Forward pass
X = np.random.randn(32, 30)  # Batch de 32 samples
output = layer.forward(X)    # Shape: (32, 24)
```

#### Backward Pass

```python
def backward(self, dA, learning_rate=0.01):
    """
    Passage arrière (backpropagation)
    
    Input: 
        dA: Gradient de la couche suivante (batch_size, output_size)
        learning_rate: Pour update immédiate
    
    Output:
        dA_prev: Gradient pour couche précédente
    
    Calculs:
        dZ = dA * activation'(Z)
        dW = A_prev^T @ dZ / m
        db = sum(dZ) / m
        dA_prev = dZ @ W^T
    """
    m = self.A_prev.shape[0]  # batch size
    
    dZ = self.activation.backward(dA)
    
    self.dW = np.dot(self.A_prev.T, dZ) / m
    self.db = np.sum(dZ, axis=0, keepdims=True) / m
    
    dA_prev = np.dot(dZ, self.W.T)
    
    return dA_prev
```

---

## Module: `model/network.py`

### Classe `NeuralNetwork`

```python
class NeuralNetwork:
    """Réseau neuronal complet"""
    
    def __init__(self):
        self.layers = []
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }
```

#### Construire le Réseau

```python
# Méthode 1: Ajouter couches manuellement
model = NeuralNetwork()
model.add_layer(30, 24, activation='relu', initializer='he_uniform')
model.add_layer(24, 24, activation='relu', initializer='he_uniform')
model.add_layer(24, 1, activation='sigmoid', initializer='xavier_uniform')

# Méthode 2: À partir configuration
config = [
    {'input_size': 30, 'output_size': 24, 'activation': 'relu'},
    {'input_size': 24, 'output_size': 24, 'activation': 'relu'},
    {'input_size': 24, 'output_size': 1, 'activation': 'sigmoid'}
]
model = NeuralNetwork(config)
```

#### Forward Pass Complet

```python
def forward(self, X):
    """
    Traverse toutes les couches
    
    Input: X shape (batch_size, 30)
    Output: predictions shape (batch_size, 1)
    """
    A = X
    for layer in self.layers:
        A = layer.forward(A)
    return A

# Utilisation
predictions = model.forward(X_train)  # (427, 1)
```

#### Backward Pass Complet

```python
def backward(self, dA, learning_rate):
    """
    Rétropropage du gradient
    
    Traverse les couches en sens inverse
    """
    for layer in reversed(self.layers):
        dA = layer.backward(dA, learning_rate)
        layer.update_weights(learning_rate)
```

#### Persistance du Modèle

```python
# Sauvegarder
model.save_weights('model.json')
model.save_history('history.json')

# Charger
model.load_weights('model.json')
model.load_history('history.json')
```

Structure JSON sauvegarder:

```json
[
  {
    "layer": 0,
    "input_size": 30,
    "output_size": 24,
    "activation": "relu",
    "W": [[0.123, 0.456, ...], ...],
    "b": [[0.1, 0.2, ...]]
  },
  ...
]
```

---

## Module: `training/losses.py`

### Classe `BinaryCrossEntropy`

```python
class BinaryCrossEntropy(Loss):
    """Perte pour classification binaire"""
    
    def compute(self, y_true, y_pred):
        """
        E = -(1/N) * Σ[y*log(p) + (1-y)*log(1-p)]
        
        Input:
            y_true: Labels (0 ou 1)
            y_pred: Probabilités prédites
        Output:
            Loss scalar
        """
        epsilon = 1e-7
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        
        m = y_true.shape[0]
        loss = -(1/m) * np.sum(
            y_true * np.log(y_pred) + 
            (1 - y_true) * np.log(1 - y_pred)
        )
        return loss
    
    def gradient(self, y_true, y_pred):
        """
        dL/dz = y_pred - y_true
        (combiné avec sigmoid output)
        """
        m = y_true.shape[0]
        return (y_pred - y_true) / m
```

Utilisation:

```python
from src.training.losses import BinaryCrossEntropy

loss_fn = BinaryCrossEntropy()

y_true = np.array([[1], [0], [1], [1]])
y_pred = np.array([[0.9], [0.2], [0.8], [0.7]])

loss = loss_fn.compute(y_true, y_pred)  # ~0.12
gradient = loss_fn.gradient(y_true, y_pred)
```

---

## Module: `training/trainer.py`

### Classe `Trainer`

```python
class Trainer:
    """Responsable de l'entraînement du réseau"""
    
    def __init__(self, model, loss='binary_crossentropy',
                 learning_rate=0.01, batch_size=32):
        self.model = model
        self.loss_fn = get_loss(loss)
        self.learning_rate = learning_rate
        self.batch_size = batch_size
```

#### Boucle d'Entraînement

```python
def fit(self, X_train, y_train, X_val, y_val, 
        epochs=100, verbose=True):
    """
    Entraîner le réseau
    
    Input:
        X_train, y_train: Données d'entraînement
        X_val, y_val: Données validation
        epochs: Nombre d'epochs
    """
    for epoch in range(1, epochs + 1):
        
        # Entraîner une epoch
        train_loss = self.train_epoch(X_train, y_train)
        
        # Prédire sur validation
        y_pred = self.model.forward(X_val)
        val_loss = self.loss_fn.compute(y_val, y_pred)
        
        # Calculer accuracy
        train_acc = self._compute_accuracy(y_train, 
                                          self.model.forward(X_train))
        val_acc = self._compute_accuracy(y_val, y_pred)
        
        # Sauvegarder historique
        self.model.history['train_loss'].append(train_loss)
        self.model.history['val_loss'].append(val_loss)
        self.model.history['train_acc'].append(train_acc)
        self.model.history['val_acc'].append(val_acc)
        
        # Afficher progrès
        if verbose and epoch % 10 == 0:
            print(f"Epoch {epoch}/{epochs}")
            print(f"  Loss: {train_loss:.4f} - "
                  f"Val Loss: {val_loss:.4f}")
```

#### Entraîner une Epoch

```python
def train_epoch(self, X_train, y_train):
    """Une epoch = parcourir tous les minibatches"""
    
    # Créer minibatches
    batches_X, batches_y = self._create_batches(X_train, y_train)
    
    epoch_loss = 0.0
    
    for X_batch, y_batch in zip(batches_X, batches_y):
        
        # 1. Forward pass
        y_pred = self.model.forward(X_batch)
        
        # 2. Calculer loss
        batch_loss = self.loss_fn.compute(y_batch, y_pred)
        epoch_loss += batch_loss
        
        # 3. Backward pass
        dA = self.loss_fn.gradient(y_batch, y_pred)
        self.model.backward(dA, self.learning_rate)
    
    # Moyenne sur tous les batches
    avg_loss = epoch_loss / len(batches_X)
    return avg_loss
```

#### Créer Mini-Batches

```python
def _create_batches(self, X, y):
    """Diviser données en mini-batches"""
    
    n_samples = X.shape[0]
    indices = np.arange(n_samples)
    np.random.shuffle(indices)  # Mélanger
    
    X_shuffled = X[indices]
    y_shuffled = y[indices]
    
    batches_X, batches_y = [], []
    
    for i in range(0, n_samples, self.batch_size):
        batches_X.append(X_shuffled[i:i+self.batch_size])
        batches_y.append(y_shuffled[i:i+self.batch_size])
    
    return batches_X, batches_y
```

---

## Module: `utils/data_loader.py`

### Classe `DataLoader`

```python
class DataLoader:
    """Charger et prétraiter les données"""
    
    @staticmethod
    def load_csv(filepath):
        """Charger CSV"""
        df = pd.read_csv(filepath)
        return df
    
    @staticmethod
    def split_features_labels(df, label_column='diagnosis'):
        """Séparer features et labels"""
        X = df.drop(columns=[label_column]).values
        y = df[[label_column]].values
        return X, y
    
    @staticmethod
    def encode_labels(y, label_mapping=None):
        """Convertir labels catégoriques en nombres"""
        if label_mapping is None:
            unique = np.unique(y)
            label_mapping = {label: i for i, label in enumerate(unique)}
        
        y_encoded = np.arry([[label_mapping[label[0]]] 
                            for label in y])
        return y_encoded, label_mapping
    
    @staticmethod
    def normalize_features(X_train, X_val=None, X_test=None):
        """Normaliser avec StandardScaler"""
        scaler = StandardScaler()
        X_train_norm = scaler.fit_transform(X_train)
        
        X_val_norm = scaler.transform(X_val) if X_val is not None else None
        X_test_norm = scaler.transform(X_test) if X_test is not None else None
        
        return X_train_norm, X_val_norm, X_test_norm, scaler
    
    @staticmethod
    def train_val_split(X, y, val_split=0.2, random_state=42):
        """Diviser en train et validation"""
        return train_test_split(X, y, test_size=val_split, 
                               random_state=random_state)
```

#### Workflow Complet

```python
# Pipeline complète
X_train, X_val, y_train, y_val, label_map, scaler = \
    DataLoader.prepare_data('cancer.csv')

# Utilisation
print(f"Train shape: {X_train.shape}")  # (342, 30)
print(f"Val shape: {X_val.shape}")      # (85, 30)
print(f"Labels: {label_map}")           # {'M': 1, 'B': 0}
```

---

## Module: `utils/visualization.py`

```python
def plot_learning_curves(history, save_path=None):
    """Tracer les courbes d'apprentissage"""
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    epochs = np.arange(len(history['train_loss']))
    
    # Loss
    ax1.plot(epochs, history['train_loss'], 'b-', label='Train')
    ax1.plot(epochs, history['val_loss'], 'r-', label='Validation')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    
    # Accuracy
    ax2.plot(epochs, history['train_acc'], 'b-', label='Train')
    ax2.plot(epochs, history['val_acc'], 'r-', label='Validation')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    
    if save_path:
        plt.savefig(save_path, dpi=300)
    
    plt.show()
```

---

## Module: `src/main.py`

### CLI Entry Point

```python
def main():
    """Point d'entrée principal avec CLI"""
    
    parser = argparse.ArgumentParser()
    
    parser.add_argument('--mode', choices=['prepare', 'train', 'predict', 'all'],
                       default='all')
    parser.add_argument('--dataset', type=str)
    parser.add_argument('--layers', type=int, nargs='+')
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--learning-rate', type=float, default=0.01)
    parser.add_argument('--batch-size', type=int, default=32)
    
    args = parser.parse_args()
    
    if args.mode in ['prepare', 'all']:
        prepare_dataset(args.dataset, args.data_dir)
    
    if args.mode in ['train', 'all']:
        train_model(args.data_dir, args.model_dir, args.layers, ...)
    
    if args.mode in ['predict', 'all']:
        predict(args.data_dir, args.model_dir)
```

---

## Flux d'Exécution Complet

```
mlp.py (Point d'entrée)
  │
  └→ src/main.py (CLI parsing)
      │
      ├→ MODE 'prepare'
      │   └→ utils/data_loader.py
      │       • Charger CSV
      │       • Encoder labels
      │       • Normaliser
      │       • Diviser train/val
      │       • Sauvegarder NPZ
      │
      ├→ MODE 'train'
      │   └→ training/trainer.py
      │       ├→ model/network.py (Créer réseau)
      │       │   └→ model/layer.py (Ajouter couches)
      │       │       └→ model/activations.py (Activation)
      │       │
      │       ├→ Boucle epochs
      │       │   ├→ train_epoch()
      │       │   │   ├→ network.forward()
      │       │   │   │   └→ layer.forward() × N
      │       │   │   │
      │       │   │   ├→ loss.compute()
      │       │   │   │
      │       │   │   └→ network.backward()
      │       │   │       └→ layer.backward() × N
      │       │   │
      │       │   └→ evaluate() sur validation
      │       │
      │       └→ Sauvegarder poids + historique
      │
      ├→ MODE 'predict'
      │   └→ Charger modèle
      │       └→ Forward pass
      │           └→ Calculer loss & accuracy
      │
      └→ utils/visualization.py
          └→ Tracer courbes d'apprentissage
```

---

## Exemple Complet: Utiliser le Code

```python
from src.model import NeuralNetwork
from src.training import Trainer, BinaryCrossEntropy
from src.utils import DataLoader, plot_learning_curves
import numpy as np

# 1. Charger et préparer données
X_train, X_val, y_train, y_val, label_map, scaler = \
    DataLoader.prepare_data('cancer.csv')

# 2. Créer réseau
model = NeuralNetwork()
model.add_layer(30, 24, activation='relu', weights_initializer='he_uniform')
model.add_layer(24, 24, activation='relu', weights_initializer='he_uniform')
model.add_layer(24, 1, activation='sigmoid', weights_initializer='xavier_uniform')

model.get_summary()

# 3. Créer trainer
trainer = Trainer(model, loss='binary_crossentropy', 
                 learning_rate=0.01, batch_size=32)

# 4. Entraîner
history = trainer.fit(X_train, y_train, X_val, y_val, 
                     epochs=100, verbose=True)

# 5. Sauvegarder
model.save_weights('model.json')

# 6. Visualiser
plot_learning_curves(history, 'curves.png')

# 7. Prédire
predictions = model.predict(X_val)
print(f"Accuracy: {trainer._compute_accuracy(y_val, predictions)}")
```

Résultat:

```
Model Summary
============================================================
Layer 1: DenseLayer(input=30, output=24, activation=relu)
  Parameters: 744
Layer 2: DenseLayer(input=24, output=24, activation=relu)
  Parameters: 600
Layer 3: DenseLayer(input=24, output=1, activation=sigmoid)
  Parameters: 25
============================================================
Total parameters: 1,369

Epoch 100/100 - loss: 0.0640 - val_loss: 0.0474 - acc: 0.9823 - val_acc: 0.9647
Accuracy: 0.964706
```

Mission accomplie! 🎯
