# Guide Pratique: Exemples Concrets

## Exemples Pas à Pas

### Exemple 1: Comprendre le Forward Pass

#### Scénario

Nous avons un cas de cancer avec **3 features** (pour simplifier) :

```
Features du patient:
  - Rayon moyen: 0.5 (normalisé)
  - Texture: 0.3 (normalisé)  
  - Périmètre: 0.8 (normalisé)

Réseau ultra simple: 3 → 2 → 1
```

#### État Initiale des Poids

```
Couche 1 (Input → Hidden): 3 inputs, 2 outputs
┌─────────────────┐
│ W1 = [[0.1, 0.2],
│       [0.3, 0.4],
│       [0.5, 0.6]]
│ b1 = [0.1, 0.1]
└─────────────────┘

Couche 2 (Hidden → Output): 2 inputs, 1 output
┌─────────────────┐
│ W2 = [[0.7],
│       [0.8]]
│ b2 = [0.1]
└─────────────────┘
```

#### Calculs du Forward Pass

**Couche 1 - Calcul de z1:**

```
z1 = X @ W1 + b1

X = [0.5, 0.3, 0.8]  (le patient)

z1[0] = (0.5 × 0.1) + (0.3 × 0.3) + (0.8 × 0.5) + 0.1
      = 0.05 + 0.09 + 0.40 + 0.1
      = 0.64

z1[1] = (0.5 × 0.2) + (0.3 × 0.4) + (0.8 × 0.6) + 0.1
      = 0.10 + 0.12 + 0.48 + 0.1
      = 0.80

z1 = [0.64, 0.80]
```

**Couche 1 - Application de ReLU:**

```
a1 = ReLU(z1) = [max(0, 0.64), max(0, 0.80)]
   = [0.64, 0.80]  (positif, donc inchangé)
```

**Couche 2 - Calcul de z2:**

```
z2 = a1 @ W2 + b2
   = [0.64, 0.80] @ [[0.7], [0.8]] + 0.1
   = (0.64 × 0.7) + (0.80 × 0.8) + 0.1
   = 0.448 + 0.64 + 0.1
   = 1.188
```

**Couche 2 - Application de Sigmoid:**

```
a2 = sigmoid(1.188)
   = 1 / (1 + e^(-1.188))
   = 1 / (1 + 0.305)
   = 1 / 1.305
   = 0.766

Prédiction finale: 0.766
Signifie: 76.6% de probabilité que le cancer soit malin
```

### Exemple 2: Comprendre le Backward Pass

#### Continuation de l'Exemple 1

```
Vraie valeur: y = 1 (c'est effectivement malin)
Prédiction: ŷ = 0.766

Loss = -[1 × log(0.766) + 0 × log(0.234)]
     = -log(0.766)
     = 0.266
```

#### Calcul des Gradients

**Gradient de sortie:**

```
dL/dŷ = -(y/ŷ) + (1-y)/(1-ŷ)
      = -(1/0.766) + 0
      = -1.305

Ou simplement (car on utilise BCE + sigmoid):
dL/dz2 = ŷ - y = 0.766 - 1 = -0.234
```

**Gradient pour W2:**

```
dW2 = a1^T @ dL/dz2 / batch_size
    = [0.64, 0.80] @ [-0.234] / 1
    = [0.64 × (-0.234), 0.80 × (-0.234)]
    = [-0.150, -0.187]
```

**Gradient pour b2:**

```
db2 = dL/dz2 / batch_size
    = -0.234 / 1
    = -0.234
```

**Rétropropager vers couche 1:**

```
dL/da1 = dL/dz2 @ W2^T
       = [-0.234] @ [[0.7], [0.8]]^T
       = [-0.234] @ [0.7, 0.8]
       = [-0.164, -0.187]
```

**Appliquer ReLU backward:**

```
dL/dz1 = dL/da1 * ReLU'(z1)
       = [-0.164, -0.187] * [1, 1]  (z1 > 0, donc 1)
       = [-0.164, -0.187]
```

**Gradient pour W1:**

```
dW1 = X^T @ dL/dz1 / batch_size
    = [0.5, 0.3, 0.8]^T @ [-0.164, -0.187] / 1
    = [[0.5 × -0.164, 0.5 × -0.187],
       [0.3 × -0.164, 0.3 × -0.187],
       [0.8 × -0.164, 0.8 × -0.187]]
    = [[-0.082, -0.094],
       [-0.049, -0.056],
       [-0.131, -0.150]]
```

**Gradient pour b1:**

```
db1 = dL/dz1 / batch_size
    = [-0.164, -0.187]
```

#### Mise à Jour des Poids

Avec learning_rate = 0.1 :

**Mise à jour W2:**

```
W2_new = W2 - learning_rate × dW2
       = [0.7]   - 0.1 × [-0.150]
         [0.8]             [-0.187]
       = [0.7 + 0.015]
         [0.8 + 0.0187]
       = [0.7150]
         [0.8187]

Les poids ont augmenté légèrement (dans la bonne direction)
```

**Mise à jour b2:**

```
b2_new = 0.1 - 0.1 × (-0.234)
       = 0.1 + 0.0234
       = 0.1234
```

### Exemple 3: Entraînement sur un Mini-Batch

#### Scénario: 2 patients

```
Patient 1:
  Features: [0.5, 0.3, 0.8]
  Label: 1 (malin)

Patient 2:
  Features: [0.2, 0.6, 0.4]
  Label: 0 (bénin)

Batch size: 2
```

#### Forward Pass (Batch)

```
X (batch) = [[0.5, 0.3, 0.8],
             [0.2, 0.6, 0.4]]

Z1 = X @ W1 + b1
   = [[0.64, 0.80],
      [0.45, 0.62]]

A1 = ReLU(Z1)
   = [[0.64, 0.80],
      [0.45, 0.62]]

Z2 = A1 @ W2 + b2
   = [[1.188],
      [0.873]]

A2 = sigmoid(Z2)
   = [[0.766],
      [0.706]]

Prédictions (batch):
  Patient 1: 0.766 (correct! ≈1)
  Patient 2: 0.706 (incorrect, devrait être ≈0)
```

#### Loss (Batch)

```
Loss = Mean([Loss_patient1, Loss_patient2])
     = Mean([-log(0.766), -log(1-0.706)])
     = Mean([0.266, 1.204])
     = 0.735

Loss élevée = mauvaises prédictions, besoin d'apprendre
```

### Exemple 4: Évolution à Travers les Epochs

```
Epoch 1:
  Training Loss: 0.695
  Validation Loss: 0.702
  Training Acc: 52% (on pire que un flip de pièce!)
  
  Les poids sont aléatoires, le modèle n'a rien appris

Epoch 10:
  Training Loss: 0.456
  Validation Loss: 0.478
  Training Acc: 78%
  
  Commencer à distinguer les patterns

Epoch 25:
  Training Loss: 0.154
  Validation Loss: 0.162
  Training Acc: 93%
  
  Le modèle apprend bien

Epoch 50:
  Training Loss: 0.067
  Validation Loss: 0.065
  Training Acc: 97%
  Validation Acc: 96%
  
  Convergence! Le modèle est bon

Epoch 100:
  Training Loss: 0.064
  Validation Loss: 0.047
  Training Acc: 98.2%
  Validation Acc: 96.5%
  
  Très bon résultat final
```

---

## Checklists Pratiques

### ✓ Avant de Lancer l'Entraînement

- [ ] Fichier dataset téléchargé
- [ ] Python et dépendances installés
- [ ] Variables d'environnement configurées
- [ ] Dossier `data/` créé
- [ ] Dossier `saved_models/` créé
- [ ] Test d'import réussi

### ✓ Pendant l'Entraînement

- [ ] Vérifier que loss décroît
- [ ] Vérifier que accuracy augmente
- [ ] Vérifier que validation loss ne diverge pas
- [ ] Vérifier que pas d'erreurs dans les calculs

### ✓ Après l'Entraînement

- [ ] Courbes d'apprentissage visibles dans le graphe
- [ ] Modèle sauvegardé dans `saved_models/`
- [ ] Historique d'entraînement sauvegardé
- [ ] Validation accuracy ≥ 90%

---

## Pièges Communs et Solutions

### Piège 1: "Perte toujours 0.69"

```
Symptôme:
  Toutes les epochs: loss ≈ 0.693

Explication:
  0.693 ≈ log(2) = loss par défaut quand le réseau
  prédit toujours 0.5 (aléatoire)
  
Solution:
  ✗ Poids mal initialisés
  ✗ Learning rate trop petit (le réseau n'apprend rien)
  ✓ Augmenter learning_rate à 0.05-0.1
  ✓ Vérifier l'initialisation des poids
```

### Piège 2: "NaN dans les calculs"

```
Symptôme:
  Loss devient NaN après quelques epochs
  
Cause:
  Gradient explosion (learning rate trop haut)
  
Solution:
  ✓ Réduire learning_rate (0.1 → 0.01)
  ✓ Augmenter batch_size (32 → 64)
  ✓ Normaliser les features
```

### Piège 3: "Batch size trop grand"

```
Symptôme:
  Training lent, pas assez d'updates
  Loss ne décroît pas
  
Cause:
  Batch size = 1000 (trop pour petit dataset)
  
Solution:
  ✓ Réduire batch_size à 16, 32, ou 64
```

### Piège 4: "Trop de couches cachées"

```
Symptôme:
  Training très lent
  Peu d'amélioration
  
Cause:
  Architecture trop complexe pour le problème
  Exemple: 30 → 256 → 128 → 64 → 32 → 1
  
Solution:
  ✓ Réduire: 30 → 24 → 24 → 1
```

---

## Métriques à Suivre

### Loss (Perte)

```
Bon comportement:
  ↓↓↓↓↓
  Décroît continuellement
  
Mauvais comportement:
  → → → (plat)  = pas d'apprentissage
  ↑ ↓ ↑ ↓       = instabilité
  ↑ ↑ ↑         = divergence
```

### Accuracy (Précision)

```
Bon comportement:
  ↑↑↑↑↑
  Augmente continuellement
  
Spécifiquement pour ce projet:
  Train Acc: 98%
  Val Acc:   96%
  → Gap petit = pas overfitting
  Différence acceptable
```

### Overfit vs Underfit

```
UNDERFIT (Sous-apprentissage):
  Training Loss:   0.30 ↗ Élevée
  Validation Loss: 0.32 ↗ Pareil
  → Réseau trop faible
  
NORMAL (Bon apprentissage):
  Training Loss:   0.05 ↓ Basse
  Validation Loss: 0.065 ↓ Légèrement plus haute
  → Good! Petit gap c'est normal
  
OVERFIT (Surapprentissage):
  Training Loss:   0.01 ↓ Très basse
  Validation Loss: 0.25 ↑ Très haute
  → Réseau a mémorisé les données
```

---

## Hypothèses Importantes

### Normalisation des Features

```
AVANT (mauvais):
  Feature 1: [100, 200, 150] (grande magnitude)
  Feature 2: [0.001, 0.002] (petite magnitude)
  
  → Les poids préfèrent Feature 1 artificiellement

APRÈS (bon):
  Tous les features dans [-1, 1] ou [0, 1]
  → Poids peuvent être apris équitablement
```

### Train/Validation Split

```
Objectif: Mesurer la VRAIE performance

MAUVAIS:
  Tester sur train set
  Accuracy 98% (mais ce sont les données connues!)

BON:
  Train: 80% des données
  Validation: 20% des données (jamais vues!)
  
  Train Acc: 98% (sur données connues)
  Val Acc:   96% (sur données nouvelles)
  → Vraie mesure de performance
```

### Seed pour Reproducibilité

```
Première exécution:
  numpy.random.seed(42)
  Résultats: Loss = 0.047
  
Deuxième exécution (sans seed):
  Résultats différents chaque fois!
  
Solution:
  Utiliser le même seed permet de reproduire exactement
```

---

## Optimisations Futures

### Adam Optimizer (vs Gradient Descent Simple)

```
Gradient Descent:
  w = w - learning_rate × gradient
  
Adam (Adaptif Moment Estimation):
  • Adapte le learning rate par paramètre
  • Mémorise les gradients précédents
  • Converge plus vite
  • Résultat: 2-3x plus rapide
```

### Early Stopping

```
Sans early stopping:
  Epoch 100: Val Loss = 0.048 (meilleur)
  Epoch 101: Val Loss = 0.050 (pire, continue)
  Epoch 102: Val Loss = 0.053 (pire)
  ...continue jusqu'à 1000 epochs
  
Avec early stopping:
  Epoch 100: Val Loss = 0.048 (meilleur)
  Epoch 101: Val Loss = 0.050 (pire)
  Epoch 102: Val Loss = 0.053 (pire)
  → Arrêt! Revert à epoch 100
  
  Résultat: Économise 900 epochs inutiles
```

### Dropout (Anti-Overfitting)

```
Dropout = Désactiver aléatoirement 50% des neurones

Sans dropout:
  Réseau surfit facilement
  
Avec dropout:
  Chaque neurone doit être utile indépendamment
  Empêche la co-adaptation
  Meilleur dans distribution nouvelle
```

---

## Évaluation du Modèle Final

### Confusion Matrix

```
                    Prédiction
                 Malin    Bénin
Réalité  Malin    TP       FN     (True/False Positive)
         Bénin    FP       TN     (True/False Negative)

Exemple:
        Malin: 112    Bénin: 8
Malin:   98        2
Bénin:    5      137

Sens: 98/(98+2) = 98% des cas malins sont détectés
Spécificité: 137/(137+5) = 96% des cas bénins sont correctement identifiés
```

### Courbes ROC-AUC

```
Montre le trade-off entre:
  - True Positive Rate (Excellents cas détectés)
  - False Positive Rate (Cas bénins mal classés)

AUC = 0.98 (excelent)
AUC = 0.90 (bon)
AUC = 0.70 (acceptable)
AUC = 0.50 (aléatoire)
```

---

## Résumé: Le Parcours Complet

```
1. Dataset non estructuré
           ↓
2. Normalisation
           ↓
3. Initialisation randomisée du réseau
           ↓
4. Forward pass (prédictions)
           ↓
5. Calcul loss
           ↓
6. Backward pass (gradients)
           ↓
7. Update des poids
           ↓
8. Répéter 4-7 pendant 100 epochs
           ↓
9. Évaluation sur validation set
           ↓
10. Sauvegarde du modèle
           ↓
11. Test sur nouvelles données
           ↓
12. ✓ Prédictions correctes à 96%!
```

Maintenant que tu comprends tout, tu es prêt à explorer le code source et à faire tes propres modifications! 🚀
