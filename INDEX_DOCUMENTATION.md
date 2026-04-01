# 📚 Index de Documentation - Multilayer Perceptron

Bienvenue! Cette page te guide vers la bonne documentation selon ce que tu cherches.

---

## 🎯 Selon Tes Besoins

### "Je veux comprendre le concept"
→ Lire: [**DOCUMENTATION.md**](DOCUMENTATION.md)
- Concept du projet
- Qui a inventé ça et pourquoi
- Qu'est-ce qu'un perceptron
- Fonctions d'activation
- Gradient descent
- Backpropagation

### "Je veux voir des exemples concrets"
→ Lire: [**EXEMPLES_PRATIQUES.md**](EXEMPLES_PRATIQUES.md)
- Forward pass pas à pas
- Backward pass pas à pas
- Calculs mathématiques expliqués
- Checklists pratiques
- Pièges communs et solutions
- Évolution à travers les epochs

### "Je veux lancer le code"
→ Lire: [**QUICKSTART.md**](QUICKSTART.md)
- Installation rapide
- Commandes pour démarrer
- Configuration par défaut
- Structure du projet

### "Je veux comprendre le code"
→ Lire: [**ARCHITECTURE_CODE.md**](ARCHITECTURE_CODE.md)
- Structure des modules
- Classe par classe
- Méthodes principales
- Flux d'exécution
- Exemples d'utilisation du code

### "Je ne sais pas par où commencer"
→ Suit ce parcours:
1. [QUICKSTART.md](QUICKSTART.md) - 5 min pour comprendre de quoi il s'agit
2. [DOCUMENTATION.md](DOCUMENTATION.md) - 20 min pour les concepts
3. [EXEMPLES_PRATIQUES.md](EXEMPLES_PRATIQUES.md) - 15 min pour voir des calculs
4. [ARCHITECTURE_CODE.md](ARCHITECTURE_CODE.md) - 15 min pour explorer le code
5. [README.md](README.md) - Documentation API complète

---

## 📖 Fichiers de Documentation

| Fichier | Contenu | Durée | Niveau |
|---------|---------|-------|--------|
| [README.md](README.md) | Guide complet, API | 30 min | Intermédiaire |
| [QUICKSTART.md](QUICKSTART.md) | Démarrer rapidement | 10 min | Débutant |
| [DOCUMENTATION.md](DOCUMENTATION.md) | Concepts fondamentaux | 45 min | Débutant |
| [EXEMPLES_PRATIQUES.md](EXEMPLES_PRATIQUES.md) | Calculs et exemples | 30 min | Débutant |
| [ARCHITECTURE_CODE.md](ARCHITECTURE_CODE.md) | Code source détaillé | 40 min | Intermédiaire |
| [IMPLEMENTATION.md](IMPLEMENTATION.md) | Détails implémentation | 25 min | Avancé |

---

## 🔍 Recherche Rapide par Sujet

### Activations
- Sigmoid: [DOCUMENTATION.md#sigmoid](DOCUMENTATION.md) | [ARCHITECTURE_CODE.md#sigmoid](ARCHITECTURE_CODE.md)
- ReLU: [DOCUMENTATION.md#relu](DOCUMENTATION.md) | [ARCHITECTURE_CODE.md#relu](ARCHITECTURE_CODE.md)
- Softmax: [DOCUMENTATION.md#softmax](DOCUMENTATION.md)

### Forward/Backward
- Forward Pass: [DOCUMENTATION.md#forward](DOCUMENTATION.md) | [EXEMPLES_PRATIQUES.md#exemple-1](EXEMPLES_PRATIQUES.md)
- Backward Pass: [DOCUMENTATION.md#backpropagation](DOCUMENTATION.md) | [EXEMPLES_PRATIQUES.md#exemple-2](EXEMPLES_PRATIQUES.md)
- Code: [ARCHITECTURE_CODE.md#forward-pass](ARCHITECTURE_CODE.md) | [ARCHITECTURE_CODE.md#backward-pass](ARCHITECTURE_CODE.md)

### Entraînement
- Gradient Descent: [DOCUMENTATION.md#gradient-descent](DOCUMENTATION.md)
- Hyperparamètres: [EXEMPLES_PRATIQUES.md#hyperparametres](EXEMPLES_PRATIQUES.md)
- Code Trainer: [ARCHITECTURE_CODE.md#trainer](ARCHITECTURE_CODE.md)

### Données
- Chargement: [EXEMPLES_PRATIQUES.md#donnees](EXEMPLES_PRATIQUES.md)
- Normalisation: [DOCUMENTATION.md#normalisation](DOCUMENTATION.md)
- Code DataLoader: [ARCHITECTURE_CODE.md#data-loader](ARCHITECTURE_CODE.md)

### Problèmes Courants
- Tout: [EXEMPLES_PRATIQUES.md#pieges-communs](EXEMPLES_PRATIQUES.md)
- Perte statique: [EXEMPLES_PRATIQUES.md#piege-1](EXEMPLES_PRATIQUES.md)
- Perte oscille: [EXEMPLES_PRATIQUES.md#piege-2](EXEMPLES_PRATIQUES.md)
- Overfitting: [EXEMPLES_PRATIQUES.md#piege-3](EXEMPLES_PRATIQUES.md)

---

## 🚀 Parcours d'Apprentissage Recommandé

### Jour 1: Bases (2 heures)
```
1. QUICKSTART.md                 (10 min)
2. DOCUMENTATION.md sections:
   - Concept du Projet            (5 min)
   - Concepts Fondamentaux        (20 min)
3. EXEMPLES_PRATIQUES.md:
   - Exemple 1 (Forward Pass)     (15 min)

Temps total: ~50 minutes
Objectif: Comprendre ce qu'on fait
```

### Jour 2: Détails (2 heures)
```
1. DOCUMENTATION.md:
   - Architecture du Réseau       (10 min)
   - Comment Ça Marche           (25 min)
2. EXEMPLES_PRATIQUES.md:
   - Exemple 2 (Backward)        (15 min)
   - Exemple 3 (Mini-batch)      (10 min)

Temps total: ~60 minutes
Objectif: Maîtriser les calculs mathématiques
```

### Jour 3: Code (1.5 heure)
```
1. ARCHITECTURE_CODE.md:
   - Vue d'ensemble              (5 min)
   - Module model/               (15 min)
   - Module training/            (15 min)
   - Module utils/               (10 min)
   - Exemple complet             (10 min)

Temps total: ~55 minutes
Objectif: Savoir lire et modifier le code
```

### Jour 4: Pratique (2 heures)
```
1. Installer et lancer le projet              (20 min)
2. Modifier architecture                      (20 min)
3. Tester différents hyperparamètres         (30 min)
4. Ajouter une fonctionnalité simple         (30 min)

Temps total: ~2 heures
Objectif: Hands-on experience
```

---

## 💡 Trucs pour Apprendre Efficacement

### 1. Progressif
```
Commence par:
✓ Les concepts (théorie)
  → Les exemples (concrétisation)
    → Le code (implémentation)
      → Les expériences (expérimentation)
```

### 2. Mathématiques
```
Quand tu vois une formule:
1. Lis la description en mots
2. Regarde la formule mathématique
3. Vois un exemple numérique
4. Cherche dans le code
```

### 3. Code
```
Pour chaque classe:
1. Lis la docstring
2. Comprends les inputs/outputs
3. Suis un exemple d'utilisation
4. Modifie-le et observe l'effet
```

### 4. Erreurs
```
Si tu rencontreses une erreur:
1. Cherche dans EXEMPLES_PRATIQUES.md#pieges
2. Cherche dans README.md#resolution-de-problemes
3. Cherche dans DOCUMENTATION.md
4. Demande au code directement (débuggue)
```

---

## 🎓 Concept Clé à Retenir

### Le Perceptron en Une Minute

```
┌─ Entrée: [x₀, x₁, x₂, ...]
│
├─ Multiplie par poids: [w₀, w₁, w₂, ...]
│
├─ Ajoute biais: b
│
├─ Somme: z = Σ(xᵢ × wᵢ) + b
│
└─ Activation: y = σ(z)  → Sortie
```

### Apprentissage en Une Minute

```
1. Prédiction (forward)
   → y = réseau(x)

2. Erreur
   → loss = vrai - prédiction

3. Blâme (backward)
   → Qui est responsable? Les poids!

4. Correction
   → w = w - α × gradient
   → Comment? Via backpropagation

5. Répète jusqu'à convergence
```

---

## 🔗 Navigation

### Fichiers Source
- Activations: `src/model/activations.py`
  → Voir [ARCHITECTURE_CODE.md#activations](ARCHITECTURE_CODE.md)

- Couches: `src/model/layer.py`
  → Voir [ARCHITECTURE_CODE.md#layer](ARCHITECTURE_CODE.md)

- Réseau: `src/model/network.py`
  → Voir [ARCHITECTURE_CODE.md#network](ARCHITECTURE_CODE.md)

- Entraînement: `src/training/trainer.py`
  → Voir [ARCHITECTURE_CODE.md#trainer](ARCHITECTURE_CODE.md)

- Données: `src/utils/data_loader.py`
  → Voir [ARCHITECTURE_CODE.md#data-loader](ARCHITECTURE_CODE.md)

### Documentation
- API: [README.md](README.md)
- Concepts: [DOCUMENTATION.md](DOCUMENTATION.md)
- Exemples: [EXEMPLES_PRATIQUES.md](EXEMPLES_PRATIQUES.md)
- Code: [ARCHITECTURE_CODE.md](ARCHITECTURE_CODE.md)
- Implémentation: [IMPLEMENTATION.md](IMPLEMENTATION.md)

---

## 📊 Formules Importantes

```markdown
### Forward Pass
z = X × W + b
a = activation(z)

### Loss
E = -(1/N) × Σ[y×log(p) + (1-y)×log(1-p)]

### Gradient
dW = X^T × dZ / N
db = sum(dZ) / N

### Update
W ← W - α × dW
b ← b - α × db
```

Voir [DOCUMENTATION.md#concepts-fondamentaux](DOCUMENTATION.md) pour détails complets.

---

## ❓ FAQ (Fréquemment Posées)

### Q: Par où je commence?
A: [QUICKSTART.md](QUICKSTART.md) puis [DOCUMENTATION.md](DOCUMENTATION.md)

### Q: Comment ça marche mathématiquement?
A: [EXEMPLES_PRATIQUES.md#exemple-1](EXEMPLES_PRATIQUES.md) avec calculs détaillés

### Q: Comment je lance le code?
A: [QUICKSTART.md#utilisation-exemples](QUICKSTART.md)

### Q: Qu'est-ce que backpropagation?
A: [DOCUMENTATION.md#backpropagation](DOCUMENTATION.md) + [EXEMPLES_PRATIQUES.md#exemple-2](EXEMPLES_PRATIQUES.md)

### Q: Mon modèle ne converge pas!
A: [EXEMPLES_PRATIQUES.md#pieges-communs](EXEMPLES_PRATIQUES.md)

### Q: Comment je modifie le code?
A: [ARCHITECTURE_CODE.md](ARCHITECTURE_CODE.md) + essaie!

---

## 🎯 Prochaines Étapes Après Avoir Tout Compris

### Facile
- Changer l'architecture: `--layers 30 32 16 8 1`
- Changer learning rate: `--learning-rate 0.05`
- Changer epochs: `--epochs 200`

### Moyen
- Ajouter une nouvelle activation (Leaky ReLU)
- Implémenter L1/L2 regularization
- Ajouter early stopping

### Difficile
- Implémenter Adam optimizer
- Batch normalization
- Dropout regularization

---

## 📞 Besoin d'Aide?

1. **Concept pas clair?** → [DOCUMENTATION.md](DOCUMENTATION.md)
2. **Calcul pas compris?** → [EXEMPLES_PRATIQUES.md](EXEMPLES_PRATIQUES.md)
3. **Code pas trouvé?** → [ARCHITECTURE_CODE.md](ARCHITECTURE_CODE.md)
4. **Erreur à l'exécution?** → [EXEMPLES_PRATIQUES.md#pieges](EXEMPLES_PRATIQUES.md)
5. **Question général?** → Cette page!

---

## ✅ Checklist d'Apprentissage

- [ ] J'ai lu QUICKSTART
- [ ] Je comprends ce qu'est un perceptron
- [ ] Je sais comment fonctionne forward pass
- [ ] Je sais comment fonctionne backward pass
- [ ] Je peux faire un Forward pass manual sur papier
- [ ] Je peux faire un Backward pass manual sur papier
- [ ] J'ai lancé le code une fois
- [ ] J'ai modifié l'architecture
- [ ] J'ai modifié les hyperparamètres
- [ ] J'ai regardé les courbes d'apprentissage
- [ ] Je comprends ce que overfitting/underfitting signifie
- [ ] Je peux expliquer le projet à quelqu'un d'autre

---

**Dernière mise à jour:** March 29, 2026
**Statut:** Complet et testé ✓

Bonne apprentissage! 🚀
