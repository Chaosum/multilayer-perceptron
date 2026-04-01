# Multilayer Perceptron - Cancer Classification

Une implémentation complète d'un réseau de neurones multicouche (perceptron multicouche) pour prédire si un cancer est bénin ou malin basée sur le dataset du cancer du sein du Wisconsin.

## Architecture du Projet

```
multilayer-perceptron/
├── src/
│   ├── model/
│   │   ├── __init__.py
│   │   ├── activations.py      # Fonctions d'activation
│   │   ├── layer.py            # Couche Dense (fully connected)
│   │   └── network.py          # Réseau de neurones complet
│   ├── training/
│   │   ├── __init__.py
│   │   ├── trainer.py          # Boucle d'entraînement
│   │   └── losses.py           # Fonctions de perte
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── data_loader.py      # Chargement et prétraitement des données
│   │   └── visualization.py    # Tracé des courbes d'apprentissage
│   ├── __init__.py
│   └── main.py                 # Script principal
├── data/                        # Données brutes et traitées
├── saved_models/               # Modèles entraînés
├── mlp.py                      # Point d'entrée
├── requirements.txt            # Dépendances
└── README.md                   # Ce fichier
```

## Installation

### Prérequis
- Python 3.7+
- pip ou conda

### Étapes d'installation

```bash
# Clone ou télécharge le projet
cd multilayer-perceptron

# Crée un environnement virtuel (optionnel mais recommandé)
python -m venv venv
source venv/bin/activate  # Sur Windows: venv\Scripts\activate

# Installe les dépendances
pip install -r requirements.txt
```

## Utilisation

### Mode Complet (préparation + entraînement + prédiction)

```bash
python mlp.py --mode all --dataset path/to/data.csv
```

### Mode Préparation des Données

```bash
python mlp.py --mode prepare --dataset path/to/cancer_data.csv --data-dir data
```

Cela va:
1. Charger le fichier CSV
2. Séparer les features et les labels
3. Encoder les labels (M/B → 0/1)
4. Normaliser les features
5. Diviser en ensemble d'entraînement (80%) et validation (20%)
6. Sauvegarder les données traitées

### Mode Entraînement

```bash
python mlp.py --mode train --data-dir data --model-dir saved_models/default \
  --layers 30 24 24 1 \
  --epochs 100 \
  --learning-rate 0.01 \
  --batch-size 32 \
  --loss binary_crossentropy
```

Options disponibles:
- `--layers`: Architecture du réseau (défaut: [30, 24, 24, 1])
- `--epochs`: Nombre d'époques (défaut: 100)
- `--learning-rate`: Taux d'apprentissage (défaut: 0.01)
- `--batch-size`: Taille du batch (défaut: 32)
- `--loss`: Fonction de perte (défault: binary_crossentropy)

### Mode Prédiction

```bash
python mlp.py --mode predict --data-dir data --model-dir saved_models/default \
  --output predictions.csv
```

Cela va:
1. Charger le modèle entraîné
2. Faire des prédictions sur l'ensemble de validation
3. Calculer la perte et la précision
4. Sauvegarder les prédictions

## Architecture du Réseau de Neurones

Par défaut:
- **Couche d'entrée**: 30 neurones (features du dataset)
- **Couche cachée 1**: 24 neurones (activation ReLU)
- **Couche cachée 2**: 24 neurones (activation ReLU)
- **Couche de sortie**: 1 neurone (activation Sigmoid)

Le réseau utilise:
- **Initialisation des poids**: He Uniform (couches cachées), Xavier Uniform (sortie)
- **Fonction d'activation**: ReLU (couches cachées), Sigmoid (sortie)
- **Optimisation**: Gradient Descent
- **Fonction de perte**: Binary Cross-Entropy

## Fonctions d'Activation Disponibles

- `sigmoid`: 1 / (1 + e^-x)
- `relu`: max(0, x)
- `tanh`: tanh(x)
- `softmax`: Pour classification multi-classe
- `linear`: Pas d'activation

## Backpropagation

L'implémentation inclut:
1. **Forward pass**: Calcul des activations couche par couche
2. **Backward pass**: Rétropropagation du gradient
3. **Mise à jour des poids**: Descente de gradient

## Résultats Typiques

Après entraînement sur le dataset du cancer du sein:
- Perte de validation: ~0.040-0.050
- Précision de validation: ~95-97%

Les courbes d'apprentissage sont sauvegardées dans le répertoire du modèle.

## Fichiers Générés

Après entraînement:
- `weights.json`: Poids et biais du réseau
- `config.json`: Configuration d'entraînement
- `history.json`: Historique des métriques d'entraînement
- `learning_curves.png`: Graphique des courbes d'apprentissage

## Mathématiques Clés

### Perceptron (Neurone)
```
weighted_sum = Σ(x_k * w_k) + bias
output = activation(weighted_sum)
```

### Softmax (pour classification multi-classe)
```
softmax(z_i) = e^(z_i) / Σ(e^z_j)
```

### Cross-Entropy Binaire
```
E = -(1/N) * Σ[y*log(p) + (1-y)*log(1-p)]
```

### Backpropagation
```
δ = (dL/dy) * (dy/dz)
dW = (1/m) * (X^T * δ)
db = (1/m) * Σ(δ)
```

## Exemple Complet

```bash
# 1. Préparer les données
python mlp.py --mode prepare --dataset cancer_data.csv

# 2. Entraîner le modèle avec architecture personnalisée
python mlp.py --mode train --layers 30 32 16 8 1 --epochs 150 --learning-rate 0.005

# 3. Faire des prédictions
python mlp.py --mode predict --output results.csv
```

## Bonus Features

Pour améliorer le projet:
- [ ] Implémenter Adam optimizer
- [ ] Ajouter early stopping
- [ ] Implémenter dropout
- [ ] Batch normalization
- [ ] Comparaison de plusieurs architectures

## Améliorations Possibles

1. **Optimiseurs avancés**: Nesterov Momentum, RMSprop, Adam
2. **Régularisation**: L1/L2 regularization, Dropout
3. **Normalisation**: Batch Normalization
4. **Early Stopping**: Arrêter si pas d'amélioration
5. **Validation Croisée**: K-fold cross-validation
6. **Hyperparamètre**: Grid search, Random search

## Références

- [Neural Networks and Deep Learning](http://neuralnetworksanddeeplearning.com/)
- [Wikipedia - Backpropagation](https://en.wikipedia.org/wiki/Backpropagation)
- [Wisconsin Breast Cancer Dataset](https://archive.ics.uci.edu/ml/datasets/breast+cancer+wisconsin+(diagnostic))

## Auteur

Développé comme projet d'introduction aux réseaux de neurones artificiels.

## Licence

MIT License
