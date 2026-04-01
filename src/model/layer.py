"""Dense (fully connected) layer implementation."""

import numpy as np
from .activations import get_activation


class DenseLayer:
    """A dense (fully connected) layer with weights, biases and activation function."""
    
    def __init__(self, input_size, output_size, activation='sigmoid', 
                 weights_initializer='random_normal', name=None):
        """
        Initialize a dense layer.
        
        Args:
            input_size: Number of input features
            output_size: Number of output neurons
            activation: Activation function name (sigmoid, relu, tanh, softmax, linear)
            weights_initializer: Weight initialization method (random_normal, he_uniform, xavier_uniform)
            name: Layer name
        """
        self.input_size = input_size
        self.output_size = output_size
        self.activation = get_activation(activation)
        self.weights_initializer = weights_initializer
        self.name = name or f"Dense_{output_size}"
        
        # Initialize weights and biases
        self._initialize_weights()
        
        # Cache for backward pass
        self.z = None  # Pre-activation
        self.A_prev = None  # Previous layer activation
    
    def _initialize_weights(self):
        """Initialize weights using specified method."""
        if self.weights_initializer.lower() == 'random_normal':
            # Small random normal initialization
            self.W = np.random.randn(self.input_size, self.output_size) * 0.01
        elif self.weights_initializer.lower() == 'he_uniform':
            # He initialization (good for ReLU)
            limit = np.sqrt(6 / self.input_size)
            self.W = np.random.uniform(-limit, limit, (self.input_size, self.output_size))
        elif self.weights_initializer.lower() == 'xavier_uniform':
            # Xavier initialization (good for sigmoid/tanh)
            limit = np.sqrt(6 / (self.input_size + self.output_size))
            self.W = np.random.uniform(-limit, limit, (self.input_size, self.output_size))
        else:
            raise ValueError(f"Unknown initializer: {self.weights_initializer}")
        
        # Bias initialized to zero
        self.b = np.zeros((1, self.output_size))
        
        # For Adam optimizer (velocity and momentum)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
    
    def forward(self, A_prev):
        """
        Forward pass through the layer.
        
        Args:
            A_prev: Input activation from previous layer (batch_size, input_size)
            
        Returns:
            A: Output activation (batch_size, output_size)
        """
        self.A_prev = A_prev
        
        # Compute weighted sum: Z = A_prev @ W + b
        self.z = np.dot(A_prev, self.W) + self.b
        
        # Apply activation function
        A = self.activation.forward(self.z)
        
        return A
    
    def backward(self, dA, learning_rate=0.01):
        """
        Backward pass through the layer (compute gradients).
        
        Args:
            dA: Gradient of loss w.r.t. layer output (batch_size, output_size)
            learning_rate: Learning rate for weight updates
            
        Returns:
            dA_prev: Gradient to pass to previous layer
        """
        m = self.A_prev.shape[0]  # batch size
        
        # Backprop through activation function
        dZ = self.activation.backward(dA)
        
        # Compute gradients
        self.dW = np.dot(self.A_prev.T, dZ) / m
        self.db = np.sum(dZ, axis=0, keepdims=True) / m
        
        # Gradient for previous layer
        dA_prev = np.dot(dZ, self.W.T)
        
        return dA_prev
    
    def update_weights(self, learning_rate):
        """Update weights and biases using gradient descent."""
        self.W -= learning_rate * self.dW
        self.b -= learning_rate * self.db
    
    def get_weights(self):
        """Return weights for saving."""
        return {
            'W': self.W.copy(),
            'b': self.b.copy()
        }
    
    def set_weights(self, weights_dict):
        """Load weights from dictionary."""
        self.W = weights_dict['W'].copy()
        self.b = weights_dict['b'].copy()
    
    def __repr__(self):
        return (f"DenseLayer(input={self.input_size}, output={self.output_size}, "
                f"activation={self.activation.get_name()})")
