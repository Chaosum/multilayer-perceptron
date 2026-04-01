"""Loss functions for training."""

import numpy as np


class Loss:
    """Base class for loss functions."""
    
    def compute(self, y_true, y_pred):
        """Compute loss value."""
        raise NotImplementedError
    
    def gradient(self, y_true, y_pred):
        """Compute gradient of loss w.r.t. predictions."""
        raise NotImplementedError


class BinaryCrossEntropy(Loss):
    """Binary cross-entropy loss for binary classification."""
    
    def compute(self, y_true, y_pred):
        """
        Compute binary cross-entropy loss.
        E = -(1/N) * sum[y*log(p) + (1-y)*log(1-p)]
        
        Args:
            y_true: Ground truth labels (batch_size, 1) values in {0, 1}
            y_pred: Predicted probabilities (batch_size, 1) values in [0, 1]
            
        Returns:
            Loss value (scalar)
        """
        # Clip predictions to avoid log(0)
        epsilon = 1e-7
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        
        m = y_true.shape[0]
        loss = -(1/m) * np.sum(y_true * np.log(y_pred) + 
                               (1 - y_true) * np.log(1 - y_pred))
        
        return loss
    
    def gradient(self, y_true, y_pred):
        """
        Compute gradient: dL/dy_pred = -y_true/y_pred + (1-y_true)/(1-y_pred)
        Simplified: (y_pred - y_true) / (y_pred * (1 - y_pred))
        
        For numerical stability with sigmoid output:
        dL/dz = y_pred - y_true
        """
        epsilon = 1e-7
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        
        m = y_true.shape[0]
        gradient = (y_pred - y_true) / m
        
        return gradient


class CategoricalCrossEntropy(Loss):
    """Categorical cross-entropy loss for multi-class classification."""
    
    def compute(self, y_true, y_pred):
        """
        Compute categorical cross-entropy loss.
        E = -(1/N) * sum(y_true * log(y_pred))
        
        Args:
            y_true: One-hot encoded labels (batch_size, num_classes)
            y_pred: Softmax probabilities (batch_size, num_classes)
            
        Returns:
            Loss value (scalar)
        """
        epsilon = 1e-7
        y_pred = np.clip(y_pred, epsilon, 1 - epsilon)
        
        m = y_true.shape[0]
        loss = -(1/m) * np.sum(y_true * np.log(y_pred))
        
        return loss
    
    def gradient(self, y_true, y_pred):
        """
        Compute gradient for softmax + cross-entropy.
        dL/dz = y_pred - y_true
        """
        m = y_true.shape[0]
        gradient = (y_pred - y_true) / m
        
        return gradient


class MeanSquaredError(Loss):
    """Mean squared error loss."""
    
    def compute(self, y_true, y_pred):
        """
        Compute MSE loss.
        E = (1/N) * sum((y_true - y_pred)^2)
        """
        m = y_true.shape[0]
        loss = (1/m) * np.sum((y_true - y_pred) ** 2)
        return loss
    
    def gradient(self, y_true, y_pred):
        """
        Compute gradient: dL/dy_pred = 2(y_pred - y_true) / N
        """
        m = y_true.shape[0]
        gradient = (2/m) * (y_pred - y_true)
        return gradient


def get_loss(name):
    """Factory function to get loss object by name."""
    losses = {
        'binary_crossentropy': BinaryCrossEntropy,
        'bce': BinaryCrossEntropy,
        'categorical_crossentropy': CategoricalCrossEntropy,
        'cce': CategoricalCrossEntropy,
        'mse': MeanSquaredError,
        'mean_squared_error': MeanSquaredError,
    }
    
    if name.lower() not in losses:
        raise ValueError(f"Unknown loss: {name}. Available: {list(losses.keys())}")
    
    return losses[name.lower()]()
