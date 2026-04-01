"""Neural network model combining layers."""

import numpy as np
import json
from .layer import DenseLayer


class NeuralNetwork:
    """A fully connected feedforward neural network."""
    
    def __init__(self, layers_config=None):
        """
        Initialize a neural network.
        
        Args:
            layers_config: List of layer configurations or None to build manually
        """
        self.layers = []
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }
        
        if layers_config:
            self._build_from_config(layers_config)
    
    def _build_from_config(self, config):
        """Build network from layer configuration."""
        for layer_config in config:
            self.add_layer(**layer_config)
    
    def add_layer(self, input_size, output_size, activation='sigmoid', 
                  weights_initializer='random_normal', name=None):
        """Add a layer to the network."""
        layer = DenseLayer(input_size, output_size, activation, 
                          weights_initializer, name)
        self.layers.append(layer)
    
    def forward(self, X):
        """
        Forward pass through all layers.
        
        Args:
            X: Input data (batch_size, input_features)
            
        Returns:
            Output predictions (batch_size, output_size)
        """
        A = X
        for layer in self.layers:
            A = layer.forward(A)
        return A
    
    def backward(self, dA, learning_rate):
        """
        Backward pass through all layers.
        
        Args:
            dA: Gradient of loss w.r.t. output layer
            learning_rate: Learning rate for optimization
        """
        for layer in reversed(self.layers):
            dA = layer.backward(dA, learning_rate)
            layer.update_weights(learning_rate)
    
    def predict(self, X):
        """
        Make predictions on new data.
        
        Args:
            X: Input data (batch_size, input_features)
            
        Returns:
            Predictions
        """
        return self.forward(X)
    
    def get_weights(self):
        """Get all weights from all layers."""
        weights = []
        for i, layer in enumerate(self.layers):
            weights.append({
                'layer': i,
                'input_size': layer.input_size,
                'output_size': layer.output_size,
                'activation': layer.activation.get_name(),
                'weights_initializer': layer.weights_initializer,
                'W': layer.W.tolist(),
                'b': layer.b.tolist()
            })
        return weights
    
    def set_weights(self, weights):
        """Set all weights for all layers."""
        for layer_data in weights:
            layer_idx = layer_data['layer']
            self.layers[layer_idx].W = np.array(layer_data['W'])
            self.layers[layer_idx].b = np.array(layer_data['b'])
    
    def save_weights(self, filepath):
        """Save network weights to a JSON file."""
        weights = self.get_weights()
        with open(filepath, 'w') as f:
            json.dump(weights, f, indent=2)
    
    def load_weights(self, filepath):
        """Load network weights from a JSON file."""
        with open(filepath, 'r') as f:
            weights = json.load(f)
        self.set_weights(weights)
    
    def save_history(self, filepath):
        """Save training history to JSON."""
        with open(filepath, 'w') as f:
            # Convert numpy arrays to lists for JSON serialization
            history = {
                'train_loss': [float(x) for x in self.history['train_loss']],
                'train_acc': [float(x) for x in self.history['train_acc']],
                'val_loss': [float(x) for x in self.history['val_loss']],
                'val_acc': [float(x) for x in self.history['val_acc']]
            }
            json.dump(history, f, indent=2)
    
    def load_history(self, filepath):
        """Load training history from JSON."""
        with open(filepath, 'r') as f:
            self.history = json.load(f)
    
    def get_summary(self):
        """Print network architecture summary."""
        print("="*60)
        print("Model Summary")
        print("="*60)
        
        total_params = 0
        for i, layer in enumerate(self.layers):
            params = (layer.input_size * layer.output_size) + layer.output_size
            total_params += params
            
            print(f"Layer {i+1}: {layer}")
            print(f"  Shape: ({layer.input_size},) -> ({layer.output_size},)")
            print(f"  Parameters: {params:,}")
        
        print("="*60)
        print(f"Total parameters: {total_params:,}")
        print("="*60)
    
    def __repr__(self):
        return f"NeuralNetwork(layers={len(self.layers)})"
