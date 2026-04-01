"""Training module for neural networks."""

import numpy as np
from .losses import get_loss


class Trainer:
    """Trainer class for training neural networks."""
    
    def __init__(self, model, loss='binary_crossentropy', learning_rate=0.01, 
                 batch_size=32):
        """
        Initialize trainer.
        
        Args:
            model: NeuralNetwork instance
            loss: Loss function name
            learning_rate: Learning rate for gradient descent
            batch_size: Batch size for training
        """
        self.model = model
        self.loss_fn = get_loss(loss)
        self.learning_rate = learning_rate
        self.batch_size = batch_size
    
    def _create_batches(self, X, y):
        """Create mini-batches from data."""
        n_samples = X.shape[0]
        indices = np.arange(n_samples)
        np.random.shuffle(indices)
        
        X_shuffled = X[indices]
        y_shuffled = y[indices]
        
        batches_X = []
        batches_y = []
        
        for i in range(0, n_samples, self.batch_size):
            batches_X.append(X_shuffled[i:i+self.batch_size])
            batches_y.append(y_shuffled[i:i+self.batch_size])
        
        return batches_X, batches_y
    
    def train_epoch(self, X_train, y_train):
        """
        Train for one epoch.
        
        Returns:
            Average loss for the epoch
        """
        batches_X, batches_y = self._create_batches(X_train, y_train)
        
        epoch_loss = 0.0
        
        for X_batch, y_batch in zip(batches_X, batches_y):
            # Forward pass
            y_pred = self.model.forward(X_batch)
            
            # Compute loss
            batch_loss = self.loss_fn.compute(y_batch, y_pred)
            epoch_loss += batch_loss
            
            # Backward pass
            dA = self.loss_fn.gradient(y_batch, y_pred)
            self.model.backward(dA, self.learning_rate)
        
        # Average loss across batches
        avg_loss = epoch_loss / len(batches_X)
        
        return avg_loss
    
    def evaluate(self, X, y):
        """
        Evaluate model on data.
        
        Returns:
            loss: Loss value
            accuracy: Accuracy score
        """
        y_pred = self.model.forward(X)
        loss = self.loss_fn.compute(y, y_pred)
        
        # Compute accuracy
        accuracy = self._compute_accuracy(y, y_pred)
        
        return loss, accuracy
    
    def _compute_accuracy(self, y_true, y_pred):
        """Compute accuracy based on problem type."""
        # For multi-class (softmax output with one-hot labels)
        if len(y_pred.shape) > 1 and y_pred.shape[1] > 1:
            # Multi-class: argmax comparison
            pred_labels = np.argmax(y_pred, axis=1)
            true_labels = np.argmax(y_true, axis=1)
        else:
            # Binary: threshold at 0.5
            pred_labels = (y_pred.flatten() > 0.5).astype(int)
            true_labels = y_true.flatten().astype(int)
        
        accuracy = np.mean(pred_labels == true_labels)
        return accuracy
    
    def fit(self, X_train, y_train, X_val, y_val, epochs=100, verbose=True):
        """
        Train the model.
        
        Args:
            X_train: Training input
            y_train: Training labels
            X_val: Validation input
            y_val: Validation labels
            epochs: Number of epochs
            verbose: Print progress
            
        Returns:
            Training history
        """
        for epoch in range(1, epochs + 1):
            # Train epoch
            train_loss = self.train_epoch(X_train, y_train)
            train_acc = self._compute_accuracy(y_train, self.model.forward(X_train))
            
            # Evaluate on validation set
            val_loss, val_acc = self.evaluate(X_val, y_val)
            
            # Store in history
            self.model.history['train_loss'].append(train_loss)
            self.model.history['train_acc'].append(train_acc)
            self.model.history['val_loss'].append(val_loss)
            self.model.history['val_acc'].append(val_acc)
            
            # Print progress
            if verbose and epoch % max(1, epochs // 10) == 0:
                print(f"epoch {epoch:02d}/{epochs} - "
                      f"loss: {train_loss:.4f} - val_loss: {val_loss:.4f} - "
                      f"acc: {train_acc:.4f} - val_acc: {val_acc:.4f}")
        
        if verbose:
            print(f"epoch {epochs:02d}/{epochs} - "
                  f"loss: {self.model.history['train_loss'][-1]:.4f} - "
                  f"val_loss: {self.model.history['val_loss'][-1]:.4f} - "
                  f"acc: {self.model.history['train_acc'][-1]:.4f} - "
                  f"val_acc: {self.model.history['val_acc'][-1]:.4f}")
        
        return self.model.history
