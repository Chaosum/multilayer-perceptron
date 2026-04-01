"""Activation functions for neural network layers."""

import numpy as np


class Activation:
    """Base class for activation functions."""
    
    def forward(self, z):
        """Forward pass - compute activation."""
        raise NotImplementedError
    
    def backward(self, dA):
        """Backward pass - compute gradient."""
        raise NotImplementedError
    
    def get_name(self):
        """Return activation function name."""
        raise NotImplementedError


class Sigmoid(Activation):
    """Sigmoid activation function: 1 / (1 + e^-x)"""
    
    def __init__(self):
        self.output = None
    
    def forward(self, z):
        """Forward pass: sigmoid(z) = 1 / (1 + e^-z)"""
        self.output = 1 / (1 + np.exp(-np.clip(z, -500, 500)))
        return self.output
    
    def backward(self, dA):
        """Backward pass: derivative = sigmoid(z) * (1 - sigmoid(z))"""
        return dA * self.output * (1 - self.output)
    
    def get_name(self):
        return "sigmoid"


class ReLU(Activation):
    """Rectified Linear Unit: max(0, x)"""
    
    def __init__(self):
        self.z = None
    
    def forward(self, z):
        """Forward pass: relu(z) = max(0, z)"""
        self.z = z
        return np.maximum(0, z)
    
    def backward(self, dA):
        """Backward pass: derivative = 1 if z > 0, else 0"""
        return dA * (self.z > 0)
    
    def get_name(self):
        return "relu"


class Tanh(Activation):
    """Hyperbolic tangent activation function"""
    
    def __init__(self):
        self.output = None
    
    def forward(self, z):
        """Forward pass: tanh(z)"""
        self.output = np.tanh(z)
        return self.output
    
    def backward(self, dA):
        """Backward pass: derivative = 1 - tanh(z)^2"""
        return dA * (1 - self.output ** 2)
    
    def get_name(self):
        return "tanh"


class Softmax(Activation):
    """Softmax activation for output layer (multi-class probability)"""
    
    def __init__(self):
        self.output = None
    
    def forward(self, z):
        """Forward pass: softmax(z) = e^z / sum(e^z)"""
        # Subtract max for numerical stability
        z_shifted = z - np.max(z, axis=1, keepdims=True)
        exp_z = np.exp(z_shifted)
        self.output = exp_z / np.sum(exp_z, axis=1, keepdims=True)
        return self.output
    
    def backward(self, dA):
        """Backward pass for softmax with cross-entropy loss."""
        # For softmax with cross-entropy, the gradient is simply dA
        # (This is because the derivative of softmax combined with cross-entropy
        # simplifies to just the difference between prediction and target)
        return dA
    
    def get_name(self):
        return "softmax"


class Linear(Activation):
    """Linear activation (no activation)"""
    
    def forward(self, z):
        """Forward pass: z"""
        return z
    
    def backward(self, dA):
        """Backward pass: gradient = 1"""
        return dA
    
    def get_name(self):
        return "linear"


def get_activation(name):
    """Factory function to get activation object by name."""
    activations = {
        'sigmoid': Sigmoid,
        'relu': ReLU,
        'tanh': Tanh,
        'softmax': Softmax,
        'linear': Linear,
    }
    
    if name.lower() not in activations:
        raise ValueError(f"Unknown activation: {name}. Available: {list(activations.keys())}")
    
    return activations[name.lower()]()
