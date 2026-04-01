# Multilayer Perceptron - Quick Start Guide

## ✓ Installation Complete

All dependencies installed successfully:
- numpy 2.4.3
- matplotlib 3.10.8
- pandas 3.0.1
- scikit-learn 1.8.0

## Project Structure

```
src/
├── model/
│   ├── activations.py      # Sigmoid, ReLU, Tanh, Softmax, Linear
│   ├── layer.py            # DenseLayer with forward/backward
│   └── network.py          # NeuralNetwork class
├── training/
│   ├── trainer.py          # Training loop with backpropagation
│   └── losses.py           # Binary Cross-Entropy, Categorical Cross-Entropy, MSE
├── utils/
│   ├── data_loader.py      # Data loading & preprocessing
│   └── visualization.py    # Learning curves visualization
└── main.py                 # Main CLI entry point

data/                        # Processed datasets
saved_models/               # Trained model weights
mlp.py                      # Entry point script
README.md                   # Full documentation
```

## Key Implementation Details

### Forward Pass
```
For each layer: Z = A_prev @ W + b
For activation: A = activation(Z)
```

### Backpropagation
```
dZ = dA * activation'(Z)
dW = (1/m) * A_prev^T @ dZ
db = (1/m) * sum(dZ)
dA_prev = dZ @ W^T
```

### Support for Modular Architecture
Users can specify network layers via:
- Configuration file
- CLI arguments: `--layers 30 24 24 1`

### Mandatory Features Implemented
✓ At least 2 hidden layers
✓ Modular architecture (CLI + config file)
✓ Softmax activation on output layer
✓ Backpropagation with gradient descent
✓ Dataset train/validation split
✓ Data preprocessing & normalization
✓ Learning curves visualization
✓ Model persistence (save/load weights)
✓ Epoch-wise metrics display

## Usage Examples

### 1. Complete Pipeline
```bash
python mlp.py --mode all --dataset cancer_data.csv
```

### 2. Data Preparation Only
```bash
python mlp.py --mode prepare --dataset cancer_data.csv --data-dir data
```

### 3. Train with Custom Architecture
```bash
python mlp.py --mode train \
  --layers 30 32 16 8 1 \
  --epochs 200 \
  --learning-rate 0.005 \
  --batch-size 16
```

### 4. Make Predictions
```bash
python mlp.py --mode predict --output predictions.csv
```

## Testing

All modules tested successfully:
- ✓ Model creation
- ✓ Network summary
- ✓ Forward pass
- ✓ Backward pass
- ✓ Loss computation
- ✓ Data loading

## Next Steps for User

1. **Get dataset**: Download Wisconsin breast cancer dataset (CSV format)
   - Features: 30 columns
   - Label: 'diagnosis' column (M/B)

2. **Run training**:
   ```bash
   python mlp.py --mode all --dataset your_data.csv --epochs 100
   ```

3. **View results**:
   - Check `saved_models/default/learning_curves.png`
   - Validation metrics printed to console

4. **Customize architecture**:
   ```bash
   python mlp.py --mode train --layers 30 64 32 16 1 --epochs 150
   ```

## Bonus Features Available

Can be added:
- Adam optimizer
- Early stopping
- Dropout regularization
- L1/L2 regularization
- Batch normalization
- Confusion matrix visualization

## File Status

✓ All Python modules created and tested
✓ Requirements.txt with compatible versions
✓ .gitignore configured
✓ README.md with full documentation
✓ Entry point script ready
✓ Test suite passes

## Architecture Defaults

If not specified via CLI:
- Layers: [30, 24, 24, 1]
- Epochs: 100
- Learning rate: 0.01
- Batch size: 32
- Loss: binary_crossentropy
- Hidden activation: ReLU
- Output activation: Sigmoid

## Support

For usage help:
```bash
python mlp.py --help
```
