"""Main script for multilayer perceptron training and prediction."""

import argparse
import json
import numpy as np
import os
import sys

from src.model import NeuralNetwork
from src.training import Trainer
from src.utils import DataLoader, DataWriter, plot_learning_curves


def prepare_dataset(data_path, output_dir, val_split=0.2, random_state=42, normalize=True):
    """
    Prepare dataset: load, split into train/validation, preprocess.
    
    Args:
        data_path: Path to the dataset CSV file
        output_dir: Directory to save processed data
        val_split: Validation split ratio
        random_state: Random seed
        normalize: Whether to normalize features
    """
    print("="*60)
    print("DATA PREPARATION")
    print("="*60)
    
    # Prepare data
    X_train, X_val, y_train, y_val, label_mapping, scaler = DataLoader.prepare_data(
        data_path, 
        label_column='diagnosis',
        val_split=val_split,
        random_state=random_state,
        normalize=normalize
    )
    
    print(f"\n✓ Dataset loaded from: {data_path}")
    print(f"  Training set shape: {X_train.shape}")
    print(f"  Validation set shape: {X_val.shape}")
    print(f"  Label mapping: {label_mapping}")
    print(f"  Normalized: {normalize}")
    
    # Save processed data
    os.makedirs(output_dir, exist_ok=True)
    
    np.save(os.path.join(output_dir, 'X_train.npy'), X_train)
    np.save(os.path.join(output_dir, 'X_val.npy'), X_val)
    np.save(os.path.join(output_dir, 'y_train.npy'), y_train)
    np.save(os.path.join(output_dir, 'y_val.npy'), y_val)
    
    # Save metadata
    metadata = {
        'label_mapping': label_mapping,
        'input_size': X_train.shape[1],
        'num_classes': len(label_mapping)
    }
    with open(os.path.join(output_dir, 'metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\n✓ Processed data saved to: {output_dir}")
    
    return X_train, X_val, y_train, y_val, metadata


def train_model(data_dir, model_dir, layers=None, epochs=100, learning_rate=0.01, 
                batch_size=32, loss='binary_crossentropy', verbose=True):
    """
    Train the neural network model.
    
    Args:
        data_dir: Directory with processed data
        model_dir: Directory to save model
        layers: List of layer sizes (e.g., [30, 24, 24, 1])
        epochs: Number of training epochs
        learning_rate: Learning rate
        batch_size: Batch size
        loss: Loss function name
        verbose: Print training progress
    """
    print("\n" + "="*60)
    print("MODEL TRAINING")
    print("="*60)
    
    # Load data
    X_train = np.load(os.path.join(data_dir, 'X_train.npy'))
    X_val = np.load(os.path.join(data_dir, 'X_val.npy'))
    y_train = np.load(os.path.join(data_dir, 'y_train.npy'))
    y_val = np.load(os.path.join(data_dir, 'y_val.npy'))
    
    with open(os.path.join(data_dir, 'metadata.json'), 'r') as f:
        metadata = json.load(f)
    
    input_size = metadata['input_size']
    
    # Default architecture if not provided
    if layers is None:
        layers = [input_size, 24, 24, 1]
    
    # Build network
    print(f"\n✓ Building network with architecture: {layers}")
    
    model = NeuralNetwork()
    
    # Add layers
    for i in range(len(layers) - 1):
        input_features = layers[i]
        output_features = layers[i + 1]
        
        # Choose activation function
        if i == len(layers) - 2:  # Output layer
            activation = 'sigmoid'  # For binary classification
            initializer = 'xavier_uniform'
        else:  # Hidden layers
            activation = 'relu'
            initializer = 'he_uniform'
        
        model.add_layer(
            input_size=input_features,
            output_size=output_features,
            activation=activation,
            weights_initializer=initializer,
            name=f"layer_{i+1}"
        )
    
    model.get_summary()
    
    # Create trainer
    trainer = Trainer(
        model,
        loss=loss,
        learning_rate=learning_rate,
        batch_size=batch_size
    )
    
    # Train
    print(f"\n✓ Training for {epochs} epochs")
    print(f"  Loss: {loss}")
    print(f"  Learning rate: {learning_rate}")
    print(f"  Batch size: {batch_size}\n")
    
    history = trainer.fit(
        X_train, y_train,
        X_val, y_val,
        epochs=epochs,
        verbose=verbose
    )
    
    # Save model and history
    os.makedirs(model_dir, exist_ok=True)
    
    model.save_weights(os.path.join(model_dir, 'weights.json'))
    model.save_history(os.path.join(model_dir, 'history.json'))
    
    # Save model config
    config = {
        'architecture': layers,
        'loss': loss,
        'learning_rate': learning_rate,
        'batch_size': batch_size,
        'epochs': epochs
    }
    with open(os.path.join(model_dir, 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)
    
    print(f"\n✓ Model saved to: {model_dir}")
    
    # Plot and save learning curves
    plot_learning_curves(
        history,
        title="Learning Curves",
        save_path=os.path.join(model_dir, 'learning_curves.png'),
        show=False
    )
    
    return model, trainer


def predict(data_dir, model_dir, output_file=None):
    """
    Make predictions on validation set.
    
    Args:
        data_dir: Directory with processed data
        model_dir: Directory with trained model
        output_file: File to save predictions (optional)
    """
    print("\n" + "="*60)
    print("PREDICTION & EVALUATION")
    print("="*60)
    
    # Load data
    X_val = np.load(os.path.join(data_dir, 'X_val.npy'))
    y_val = np.load(os.path.join(data_dir, 'y_val.npy'))
    
    # Load model config
    with open(os.path.join(model_dir, 'config.json'), 'r') as f:
        config = json.load(f)
    
    # Build model
    architecture = config['architecture']
    model = NeuralNetwork()
    
    for i in range(len(architecture) - 1):
        input_features = architecture[i]
        output_features = architecture[i + 1]
        
        if i == len(architecture) - 2:
            activation = 'sigmoid'
            initializer = 'xavier_uniform'
        else:
            activation = 'relu'
            initializer = 'he_uniform'
        
        model.add_layer(
            input_size=input_features,
            output_size=output_features,
            activation=activation,
            weights_initializer=initializer,
            name=f"layer_{i+1}"
        )
    
    # Load weights
    model.load_weights(os.path.join(model_dir, 'weights.json'))
    
    print(f"\n✓ Model loaded from: {model_dir}")
    
    # Make predictions
    y_pred = model.predict(X_val)
    
    # Compute metrics
    from src.training import BinaryCrossEntropy
    loss_fn = BinaryCrossEntropy()
    loss = loss_fn.compute(y_val, y_pred)
    
    # Accuracy
    y_pred_binary = (y_pred > 0.5).astype(int)
    accuracy = np.mean(y_pred_binary == y_val)
    
    print(f"\n✓ Metrics on validation set:")
    print(f"  Loss: {loss:.6f}")
    print(f"  Accuracy: {accuracy:.6f}")
    
    # Save predictions
    if output_file:
        predictions = np.hstack([X_val, y_val, y_pred])
        np.savetxt(output_file, predictions, delimiter=',')
        print(f"\n✓ Predictions saved to: {output_file}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description='Multilayer Perceptron for Cancer Classification'
    )
    
    parser.add_argument(
        '--mode', 
        choices=['prepare', 'train', 'predict', 'all'],
        default='all',
        help='Mode: prepare dataset, train model, make predictions, or all'
    )
    
    parser.add_argument(
        '--dataset',
        type=str,
        help='Path to dataset CSV file'
    )
    
    parser.add_argument(
        '--data-dir',
        type=str,
        default='data',
        help='Directory for processed data'
    )
    
    parser.add_argument(
        '--model-dir',
        type=str,
        default='saved_models/default',
        help='Directory for saved model'
    )
    
    parser.add_argument(
        '--layers',
        type=int,
        nargs='+',
        help='Network architecture (e.g., 30 24 24 1)'
    )
    
    parser.add_argument(
        '--epochs',
        type=int,
        default=100,
        help='Number of training epochs'
    )
    
    parser.add_argument(
        '--learning-rate',
        type=float,
        default=0.01,
        help='Learning rate'
    )
    
    parser.add_argument(
        '--batch-size',
        type=int,
        default=32,
        help='Batch size'
    )
    
    parser.add_argument(
        '--loss',
        type=str,
        default='binary_crossentropy',
        help='Loss function'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        help='Output file for predictions'
    )
    
    parser.add_argument(
        '--no-normalize',
        action='store_true',
        help='Disable feature normalization'
    )
    
    args = parser.parse_args()
    
    print("\n" + "="*60)
    print("MULTILAYER PERCEPTRON - CANCER CLASSIFICATION")
    print("="*60)
    
    try:
        if args.mode in ['prepare', 'all']:
            if not args.dataset:
                raise ValueError("--dataset is required for prepare mode")
            prepare_dataset(
                args.dataset,
                args.data_dir,
                normalize=not args.no_normalize
            )
        
        if args.mode in ['train', 'all']:
            train_model(
                args.data_dir,
                args.model_dir,
                layers=args.layers,
                epochs=args.epochs,
                learning_rate=args.learning_rate,
                batch_size=args.batch_size,
                loss=args.loss
            )
        
        if args.mode in ['predict', 'all']:
            predict(
                args.data_dir,
                args.model_dir,
                output_file=args.output
            )
        
        print("\n" + "="*60)
        print("✓ PROCESS COMPLETED SUCCESSFULLY")
        print("="*60 + "\n")
        
    except Exception as e:
        print(f"\n✗ ERROR: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == '__main__':
    main()
