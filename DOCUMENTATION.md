# Multilayer Perceptron - Documentation Complète

## Table des Matières

1. [Concept du Projet](#concept-du-projet)
2. [Objectifs et Exigences](#objectifs-et-exigences)
3. [Concepts Fondamentaux](#concepts-fondamentaux)
4. [Architecture du Réseau](#architecture-du-réseau)
5. [Comment Ça Marche](#comment-ça-marche)
6. [Guide Pratique](#guide-pratique)
7. [Résolution de Problèmes](#résolution-de-problèmes)

---

## Concept du Projet

### Qu'est-ce que c'est ?

Le **Multilayer Perceptron (MLP)** est un réseau de neurones artificiel capable d'apprendre à classifier des données. Dans ce projet, nous allons le utiliser pour **prédire si un cancer est bénin ou malin** basé sur les caractéristiques d'une tumeur du sein.

### Le Problème à Résoudre

Nous avons un dataset de **569 cas de cancer du sein** avec :
- **30 caractéristiques** (features) décrivant la tumeur
  - Rayon, texture, périmètre, etc.
- **1 étiquette** (label) : Malin (M) ou Bénin (B)

**Notre objectif** : Construire un modèle capable de prédire automatiquement la classe à partir des features.

### Inspiration Biologique

Le cerveau humain fonctionne avec des **milliards de neurones** interconnectés. Le MLP mimique ce concept :
- Chaque **neurone artificiel** reçoit des **entrées** pondérées
- Applique une **fonction d'activation** (seuil)
- Produit une **sortie** vers d'autres neurones

### Historique

| Année | Événement |
|-------|-----------|
| 1948 | Alan Turing - B-type unorganised machine |
| 1957 | Frank Rosenblatt - **Perceptron** (single layer) |
| 1960s | **Boom** des réseaux de neurones |
| 1969 | Minsky & Papert - Limitation identifiée |
| 1974-1980 | **Hiver IA** - Peu de progrès |
| 1986 | **Backpropagation** redécouverte - Révolution ! |
| 2012+ | **Deep Learning** - Résurgence massive |

---

## Objectifs et Exigences

### Ce Qu'il Faut Réaliser

#### 1. Implémentation de Zéro (Sans Librairies ML)

```
❌ INTERDIT:
- TensorFlow
- PyTorch
- Keras
- scikit-learn (neural networks)

✓ AUTORISÉ:
- NumPy (calculs mathématiques)
- Matplotlib (visualisation)
- Pandas (données)
```

#### 2. Architecture Obligatoire

```
┌─────────────────────────────────────────┐
│  Input Layer        Hidden Layers       │
│  (30 features)      Output Layer        │
│                                         │
│     ●●●●●●●●●●      ●●●●●●●●●●      ● │
│     ●●●●●●●●●●  →   ●●●●●●●●●●  →  ● │
│     ●●●●●●●●●●      ●●●●●●●●●●      │
│                      (Min 2 couches)    │
│                                         │
└─────────────────────────────────────────┘

Architecture par défaut:
30 → 24 (ReLU) → 24 (ReLU) → 1 (Sigmoid)
```

#### 3. Fonctionnalités Obligatoires

| Feature | Description |
|---------|-------------|
| **Forward Pass** | Calcul des prédictions |
| **Backward Pass** | Calcul des gradients (backpropagation) |
| **Gradient Descent** | Mise à jour des poids |
| **Softmax** | Probabilités de sortie |
| **Binary Cross-Entropy** | Fonction de perte |
| **Train/Validation Split** | Séparation des données |
| **Data Normalization** | Prétraitement des features |
| **Learning Curves** | Visualisation des progrès |

#### 4. Trois Programmes (ou 1 avec modes)

```bash
# Mode 1: Preparer les données
python mlp.py --mode prepare --dataset data.csv

# Mode 2: Entraîner le modèle
python mlp.py --mode train

# Mode 3: Faire des prédictions
python mlp.py --mode predict

# Ou tout d'un coup
python mlp.py --mode all --dataset data.csv
```

---

## Concepts Fondamentaux

### 1. Le Perceptron (Neurone Unique)

#### Structure

```
        Poids
        ↓
x₀ ──→ [w₀]―――┐
               │  Somme
x₁ ──→ [w₁]―→ [Σ] ──→ [Activation] → Sortie (y)
               │     Pondérée
x₂ ──→ [w₂]―――┘
               ↓
            Biais (b)
```

#### Formule Mathématique

```
Étape 1 - Somme pondérée:
z = (x₀ × w₀) + (x₁ × w₁) + (x₂ × w₂) + b

Étape 2 - Activation:
y = activation(z)

Exemple numérique:
Entrées: x = [0.5, 0.3, 0.8]
Poids:   w = [0.2, 0.4, 0.6]
Biais:   b = 0.1

z = (0.5×0.2) + (0.3×0.4) + (0.8×0.6) + 0.1
  = 0.1 + 0.12 + 0.48 + 0.1
  = 0.8

y = sigmoid(0.8) ≈ 0.69
```

### 2. Fonctions d'Activation

#### Pourquoi les Activations ?

Sans activation → le réseau serait juste une **grosse multiplication linéaire**
Avec activation → capable d'apprendre des **patterns complexes** et non-linéaires

#### Sigmoid (Sigmoïde)

```
Formule: σ(z) = 1 / (1 + e^(-z))

Graphe:
    1.0  ┌─────────────────
         │        ╱╱╱
    0.5  │      ╱
         │    ╱
    0.0  └──┘─────────────
        -5  0  5

Caractéristiques:
- Sortie: [0, 1] (parfait pour probabilités)
- Lisse et dérivable
- PROBLÈME: Gradient faible loin de 0
```

#### ReLU (Rectified Linear Unit)

```
Formule: f(z) = max(0, z)

Graphe:
    5   │          ╱
    4   │        ╱
    3   │      ╱
    2   │    ╱
    1   │  ╱
    0   └──────────────
   -5  0  5

Caractéristiques:
- Simple et rapide
- Gradient = 1 pour z > 0 (pas de saturation)
- MODERNE et très utilisé
```

#### Tanh (Hyperbolic Tangent)

```
Formule: tanh(z) = (e^z - e^(-z)) / (e^z + e^(-z))

Graphe:
    1.0 ┌─────────────
        │       ╱╱╱╱
    0.0 ├──────
        │╱╱╱╱
   -1.0 └─────────────
       -5  0  5

Caractéristiques:
- Sortie: [-1, 1]
- Meilleur que sigmoid pour certains cas
```

#### Softmax (Classification Multi-classe)

```
Formule: softmax(z_i) = e^(z_i) / Σ(e^(z_j))

Exemple:
z = [1.0, 2.0, 0.5]
softmax(z) = [0.21, 0.58, 0.21]

Caractéristiques:
- Sortie: Probabilités qui somment à 1
- Idéal pour multi-classe
- Combiné avec cross-entropy perte
```

### 3. Gradient Descent (Descente de Gradient)

#### Le Concept

Imaginez une balle en haut d'une montagne. On veut la faire descendre au fond (minimum).

```
Perte (Error)
    │
    │     ●  (Mauvais poids - perte élevée)
    │   ╱ ╲
    │  ╱   ╲
    │╱       ╲
    └─────────●──────→ Poids
              (Bon poids - perte faible)
```

#### Comment Ça Marche

```
1. Calculer la pente (gradient) ∂Loss/∂w
   "Dans quelle direction faut-il bouger ?"

2. Bouger dans la direction opposée
   w = w - learning_rate × gradient

3. Répéter jusqu'à convergence

Analogie:
Vous êtes dans un brouillard sur une montagne.
- Vous mesurez la pente sous vos pieds (gradient)
- Vous marchez à l'encontre de la pente (direction opposée)
- Vous répétez jusqu'à atteindre le fond de la vallée
```

#### Learning Rate (Taux d'Apprentissage)

```
Learning Rate = 0.001 (Très petit)
    │     │
    │●●●●●●●●●●●●●  Converge lentement
    │
    │
    └─ Poids
    
Learning Rate = 0.1 (Bon)
    │    │
    │●●●●●●●●●  Converge rapidement
    └─ OK!
    
Learning Rate = 1.0 (Trop grand)
    │          ●
    │              ●
    │        ●
    │   ●
    └─ ●  Oscille, ne converge pas
```

### 4. Backpropagation (Rétropropagation du Gradient)

#### C'est Quoi ?

**Backpropagation** = Propagation en arrière du gradient

#### Analogie du Chaîne de Production

```
Matière Première → Usine 1 → Usine 2 → Usine 3 → Produit Fini
                                            ↓
                                        ERREUR DÉTECTÉE !
                                            ↓
                            "Qui est responsable ?"
                                            ↓
            Usine 3 : "C'est à cause de l'Usine 2"
            Usine 2 : "Non, c'est l'Usine 1"
            Usine 1 : "C'est elle qui a reçu le mauvais matériel"
```

Pareil pour le réseau :

```
            Forward Pass
        X ──→ L1 ──→ L2 ──→ L3 ──→ Ŷ
                                     ║
                                     ╚═══════════════╗
                                                    Loss
                                                     ║
        ┌───────────────────────────────────────────╨
        ↓
    Backward Pass
    δ3 ←── δ2 ←── δ1 ←── dLoss/dŷ
    
    dW3 ← calculé    dW2 ← calculé    dW1 ← calculé
```

#### Les Étapes

```
Pour chaque neurone dans la couche:

1. Recevoir le gradient de la couche suivante: dA
   "Combien je dois changer pour réduire l'erreur"

2. Calculer mon propre gradient: dZ = dA × activation'(z)
   "Adapter au fait que j'ai une activation"

3. Calculer les gradients des poids: dW = A_prev^T @ dZ / m
   "Qui doit changer et de combien"

4. Calculer le gradient pour la couche précédente: dA_prev = dZ @ W^T
   "Passer le message en arrière"

5. Mettre à jour les poids:
   W = W - learning_rate × dW
```

---

## Architecture du Réseau

### Structure Générale

```
INPUT LAYER           HIDDEN LAYERS              OUTPUT LAYER
(30 neurons)          (2 couches min)            (1 neuron)

    ●                    ●●●●●●                    ●
    ●                    ●●●●●●                    ┃ Sigmoid
    ●    W1,b1           ●●●●●●    W2,b2          ┃ 
    ●  ───────────→      ●●●●●●  ───────────→   Perte
    ●    ReLU            ●●●●●●    ReLU       (0 ou 1)
    ●                    ●●●●●●
    ...                  ...
    (30) ─────────→ (24) ─────────→ (1)

Exemple complet:
30 features
    │
    ├─→ Dense Layer 1
    │   - Poids: 30 × 24
    │   - Biais: 24
    │   - Activation: ReLU
    │
    ├─→ Dense Layer 2
    │   - Poids: 24 × 24
    │   - Biais: 24
    │   - Activation: ReLU
    │
    └─→ Dense Layer 3
        - Poids: 24 × 1
        - Biais: 1
        - Activation: Sigmoid
        - Sortie: probabilité [0, 1]
```

### Paramètres du Réseau

```
Pour couche L de 30 inputs à 24 outputs:

Poids (W): 30 × 24 = 720 paramètres
Biais (b): 24 = 24 paramètres
─────────────────────────────────
Total: 744 paramètres pour cette couche

Pour 3 couches (30→24→24→1):
Couche 1:   30×24 + 24 = 744
Couche 2:   24×24 + 24 = 600
Couche 3:   24×1  + 1  = 25
────────────────────────
Total: 1,369 paramètres à apprendre !
```

---

## Comment Ça Marche

### Phase 1: Initialisation

```
┌─────────────────────────────────────┐
│ Initialisation des Paramètres       │
├─────────────────────────────────────┤
│                                     │
│ Pour chaque couche:                │
│   • Générer poids aléatoires       │
│   • Initializer biais à zéro       │
│                                     │
│ Méthodes d'initialisation:         │
│   • Random Normal (petit)          │
│   • He Uniform (pour ReLU)         │
│   • Xavier Uniform (pour Sigmoid)  │
│                                     │
└─────────────────────────────────────┘
```

### Phase 2: Forward Pass (Prédiction)

```
Entrée d'entraînement: x = [0.5, 0.3, ..., 0.8] (30 features)

Couche 1 (Input → Hidden1):
─────────────────────────────
z1 = x @ W1 + b1  (dimensions: 24 neurones)
a1 = ReLU(z1)     (dimension: 24)

Couche 2 (Hidden1 → Hidden2):
─────────────────────────────
z2 = a1 @ W2 + b2 (dimensions: 24 neurones)
a2 = ReLU(z2)     (dimension: 24)

Couche 3 (Hidden2 → Output):
────────────────────────────
z3 = a2 @ W3 + b3 (dimension: 1 neurone)
a3 = Sigmoid(z3)  (dimension: 1)
ŷ = a3            (prédiction: entre 0 et 1)

Résultat: 0.92 (92% chance que ce soit malveillant)
```

### Phase 3: Calcul de la Perte

```
Vraie valeur (y): 1 (cas malin)
Prédiction (ŷ): 0.92
Différence: 0.08

Loss = Binary Cross-Entropy
     = -(y × log(ŷ) + (1-y) × log(1-ŷ))
     = -(1 × log(0.92) + 0 × log(0.08))
     = -(−0.083)
     = 0.083

Perte faible = BIEN !
```

### Phase 4: Backward Pass (Calcul des Gradients)

```
Erreur: 0.083

           BACKWARD PASS
              ↑ ↑ ↑
         Couche 3 (Output)
         ─────────────────
         δ3 = ŷ - y = 0.92 - 1 = -0.08
         dW3 = a2^T @ δ3 / m
         db3 = sum(δ3) / m

              ↑ ↑ ↑
         Couche 2 (Hidden1)
         ──────────────────
         δ2 = (δ3 @ W3^T) * ReLU'(z2)
         dW2 = a1^T @ δ2 / m
         db2 = sum(δ2) / m

              ↑ ↑ ↑
         Couche 1 (Hidden0)
         ───────────────────
         δ1 = (δ2 @ W2^T) * ReLU'(z1)
         dW1 = x^T @ δ1 / m
         db1 = sum(δ1) / m
```

### Phase 5: Mise à Jour des Poids

```
Avant:
W3 = [0.423, 0.891, 0.234, ..., 0.756]
b3 = 0.123

Gradient:
dW3 = [-0.0034, 0.0012, -0.0045, ..., 0.0023]
db3 = -0.0012

Learning Rate: α = 0.01

Mise à jour:
W3_new = W3 - α × dW3
       = [0.423, 0.891, 0.234, ..., 0.756]
         - 0.01 × [-0.0034, 0.0012, -0.0045, ..., 0.0023]
       = [0.4233, 0.8909, 0.2345, ..., 0.7557]

b3_new = 0.123 - 0.01 × (-0.0012)
       = 0.1231

Les poids ont changé d'une petite quantité dans la bonne direction !
```

### Phase 6: Boucle d'Entraînement

```
Pour epoch = 1 jusqu'à 100:
    
    Pour chaque mini-batch de 32 samples:
        
        1. Forward pass sur le batch
           (32 samples traversent le réseau)
        
        2. Calculer la perte moyenne
           loss = moyenne des 32 pertes
        
        3. Backward pass
           (calculer gradients pour tous les poids)
        
        4. Mettre à jour les poids
           (tous les 30×24 + 24×24 + 24 poids)
    
    Après chaque epoch:
        • Évaluer sur validation set
        • Afficher: perte train/val, précision
        • Enregistrer pour visualisation

Résultat après 100 epochs:
    Epoch 100/100 - loss: 0.0640 - val_loss: 0.0474
                   acc: 0.9823 - val_acc: 0.9647

✓ 98.2% précision en entraînement
✓ 96.5% précision en validation
```

---

## Guide Pratique

### Installation

```bash
# 1. Cloner/créer le projet
cd multilayer-perceptron

# 2. Créer envir virtuel
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Installer dépendances
pip install -r requirements.txt
```

### Utilisation Complète

```bash
# Mode ALL (recommandé pour débuter)
python mlp.py --mode all \
    --dataset data/cancer_data.csv \
    --layers 30 24 24 1 \
    --epochs 100 \
    --learning-rate 0.01 \
    --batch-size 32

Résultat:
✓ Données préparées et normalisées
✓ Réseau entraîné pendant 100 epochs
✓ Courbes d'apprentissage sauvegardées
✓ Prédictions évaluées
```

### Étape par Étape

```bash
# Étape 1: Préparer les données
python mlp.py --mode prepare --dataset data.csv

# Vérifier: fichiers créés dans `data/`
ls data/
  X_train.npy
  X_val.npy
  y_train.npy
  y_val.npy
  metadata.json

# Étape 2: Entraîner
python mlp.py --mode train \
    --layers 30 24 24 1 \
    --epochs 100

# Vérifier: modèle sauvegardé dans `saved_models/default/`
ls saved_models/default/
  weights.json
  config.json
  history.json
  learning_curves.png

# Étape 3: Prédire
python mlp.py --mode predict --output predictions.csv

# Vérifier: résultats affichés
  Loss: 0.047325
  Accuracy: 0.964706
```

### Tester Différentes Architectures

```bash
# Architecture 1: Small & Fast
python mlp.py --mode train --layers 30 16 8 1 --epochs 50

# Architecture 2: Medium (défaut)
python mlp.py --mode train --layers 30 24 24 1 --epochs 100

# Architecture 3: Large & Puissant
python mlp.py --mode train --layers 30 64 32 16 8 1 --epochs 150

# Architecture 4: Custom
python mlp.py --mode train --layers 30 32 24 16 1 --epochs 120
```

### Ajuster l'Apprentissage

```bash
# Pour convergence plus rapide
python mlp.py --mode train \
    --learning-rate 0.05 \
    --batch-size 16 \
    --epochs 100

# Pour apprentissage plus stable
python mlp.py --mode train \
    --learning-rate 0.001 \
    --batch-size 64 \
    --epochs 300

# Pour petit dataset
python mlp.py --mode train \
    --learning-rate 0.01 \
    --batch-size 32 \
    --epochs 100
```

---

## Résolution de Problèmes

### Problème 1: Perte qui Reste Élevée

```
Symptômes:
  Epoch 100 - loss: 0.5 (trop haut !)
  
Causes Possibles:
  1. Learning rate trop bas → Converge lentement
     Solution: Augmenter learning_rate (0.01 → 0.05)
  
  2. Réseau trop petit
     Solution: Ajouter couches: 30 16 8 1 → 30 32 24 16 1
  
  3. Features mal normalisées
     Solution: Vérifier que données sont normalisées [-1,1]
  
  4. Données malsaine
     Solution: Vérifier dataset, enlever outliers
```

### Problème 2: Perte qui Oscille

```
Symptômes:
  Epoch 50: loss = 0.08
  Epoch 51: loss = 0.15 ← Remonte !
  Epoch 52: loss = 0.06
  
Cause: Learning rate trop haut (overshoot)

Solution:
  Réduire learning_rate
  0.01 → 0.005 ou 0.001
```

### Problème 3: Overfitting (Surapprentissage)

```
Symptômes:
  Training loss: 0.02 ✓ Très bas
  Validation loss: 0.15 ✗ Très haut
  
Signifie: Le modèle a "mémorisé" les données
          Mais ne généralise pas bien
          
Solutions:
  1. Réduire la taille du réseau
     30 32 24 16 1 → 30 16 8 1
  
  2. Arrêter plus tôt (early stopping)
     100 epochs → 50-60 epochs
  
  3. Augmenter batch size
     32 → 64 ou 128
```

### Problème 4: Underfitting (Sous-apprentissage)

```
Symptômes:
  Training loss: 0.3 (loin du minimum)
  Validation loss: 0.31 (pareil)
  
Signifie: Le modèle est trop faible

Solutions:
  1. Augmenter la taille du réseau
     30 16 8 1 → 30 32 24 1
  
  2. Entraîner plus longtemps
     50 epochs → 200 epochs
  
  3. Augmenter learning rate (un peu)
     0.001 → 0.005
```

### Problème 5: "No Module Named numpy"

```
Solution:
  pip install numpy matplotlib pandas scikit-learn
```

---

## Résumé Visuel du Processus Complet

```
┌────────────────────────────────────┐
│  1. DONNÉES BRUTES (CSV)           │
│     569 cas, 30 features, 1 label  │
└────────────┬───────────────────────┘
             │
             ↓
┌────────────────────────────────────┐
│  2. PRÉTRAITEMENT                  │
│     - Séparer train/validation     │
│     - Normaliser features          │
│     - Encoder labels (M/B → 0/1)   │
└────────────┬───────────────────────┘
             │
             ↓
┌────────────────────────────────────┐
│  3. INITIALISATION RÉSEAU           │
│     Créer 3 couches, poids aléa    │
│     30 → 24 → 24 → 1               │
└────────────┬───────────────────────┘
             │
    ┌────────┴────────┬──────────┐
    ↓                 ↓          ↓
┌─────────┐  ┌──────────────┐  ┌──────────────┐
│ FORWARD │→ │ COMPUTE LOSS │→ │ BACKWARD     │
│ PASS    │  │ (BCE)        │  │ PASS         │
└─────────┘  └──────────────┘  │ (Gradient)   │
    ↑                           └──────────────┘
    │                                  │
    │ 4. ENTRAÎNEMENT (100 epochs)     │
    │    Boucle répétée →──────────────┘
    │    [Actualiser les poids]
    │
    └─── Chaque epoch:
         ├─ Forward pass (train)
         ├─ Backward pass (calcul)
         ├─ Update weights
         ├─ Évaluer validation set
         └─ Enregistrer métriques

             ↓
┌────────────────────────────────────┐
│  5. SAUVEGARDE                      │
│     - Poids et biais               │
│     - Historique d'entraînement    │
│     - Courbes d'apprentissage      │
└────────────┬───────────────────────┘
             │
             ↓
┌────────────────────────────────────┐
│  6. PRÉDICTIONS                     │
│     Charger modèle entraîné        │
│     Prédire sur validation set     │
│     Afficher: Loss & Accuracy      │
└────────────────────────────────────┘
```

---

## Conclusion

Le **Multilayer Perceptron** :

1. **C'est quoi** : Réseau de neurones à plusieurs couches
2. **Ça sert à quoi** : Classifier des données (malin/bénin)
3. **Comment ça marche** :
   - Forward pass: calcul des prédictions
   - Loss: mesure l'erreur
   - Backward pass: calcul des gradients
   - Update: améliore les poids
   - Répète jusqu'à convergence

4. **Résultats attendus** :
   - Training accuracy: ~98%
   - Validation accuracy: ~96%
   - Peut prédire correctement 96% des cas non-vus

Maintenant tu es prêt à explorer, modifier et améliorer le projet ! 🚀
