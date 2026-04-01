"""Data loading and preprocessing utilities."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


class DataLoader:
    """Load and preprocess datasets."""
    
    @staticmethod
    def load_csv(filepath):
        """Load dataset from CSV file."""
        df = pd.read_csv(filepath)
        return df
    
    @staticmethod
    def split_features_labels(df, label_column='diagnosis'):
        """
        Split dataframe into features and labels.
        
        Args:
            df: Pandas dataframe
            label_column: Name of the label column
            
        Returns:
            X: Features (numpy array)
            y: Labels (numpy array)
        """
        # Drop non-numeric columns (id, diagnosis) and keep only numeric features
        X = df.select_dtypes(include=['float64', 'int64']).drop(columns=[label_column], errors='ignore').values
        y = df[[label_column]].values
        return X, y
    
    @staticmethod
    def encode_labels(y, label_mapping=None):
        """
        Encode categorical labels to numeric.
        
        Args:
            y: Labels (can be strings or numeric)
            label_mapping: Dict mapping labels to numeric values
            
        Returns:
            y_encoded: Encoded labels
            label_mapping: Mapping used (returned if input was None)
        """
        if label_mapping is None:
            # Create mapping from unique labels
            unique_labels = np.unique(y.flatten())
            label_mapping = {label: i for i, label in enumerate(unique_labels)}
        
        y_encoded = np.array([[label_mapping[label[0]]] for label in y])
        
        return y_encoded, label_mapping
    
    @staticmethod
    def normalize_features(X_train, X_val=None, X_test=None):
        """
        Normalize features using StandardScaler.
        
        Fit on training data, transform all sets.
        
        Args:
            X_train: Training features
            X_val: Validation features (optional)
            X_test: Test features (optional)
            
        Returns:
            X_train_norm: Normalized training features
            X_val_norm: Normalized validation features (or None)
            X_test_norm: Normalized test features (or None)
            scaler: The fitted scaler object
        """
        scaler = StandardScaler()
        X_train_norm = scaler.fit_transform(X_train)
        
        X_val_norm = scaler.transform(X_val) if X_val is not None else None
        X_test_norm = scaler.transform(X_test) if X_test is not None else None
        
        return X_train_norm, X_val_norm, X_test_norm, scaler
    
    @staticmethod
    def train_val_split(X, y, val_split=0.2, random_state=42):
        """
        Split data into training and validation sets.
        
        Args:
            X: Feature data
            y: Labels
            val_split: Validation split ratio (0.0 to 1.0)
            random_state: Random seed for reproducibility
            
        Returns:
            X_train, X_val, y_train, y_val
        """
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=val_split, random_state=random_state
        )
        
        return X_train, X_val, y_train, y_val
    
    @staticmethod
    def prepare_data(filepath, label_column='diagnosis', val_split=0.2, 
                    random_state=42, normalize=True):
        """
        Complete data preparation pipeline.
        
        Args:
            filepath: Path to CSV file
            label_column: Name of label column
            val_split: Validation split ratio
            random_state: Random seed
            normalize: Whether to normalize features
            
        Returns:
            X_train, X_val, y_train, y_val: Prepared data
            label_mapping: Mapping of label names to indices
            scaler: Fitted scaler (if normalize=True)
        """
        # Load data
        df = DataLoader.load_csv(filepath)
        
        # Split features and labels
        X, y = DataLoader.split_features_labels(df, label_column)
        
        # Encode labels
        y, label_mapping = DataLoader.encode_labels(y)
        
        # Split into train/val
        X_train, X_val, y_train, y_val = DataLoader.train_val_split(
            X, y, val_split=val_split, random_state=random_state
        )
        
        # Normalize
        scaler = None
        if normalize:
            X_train, X_val, _, scaler = DataLoader.normalize_features(X_train, X_val)
        
        return X_train, X_val, y_train, y_val, label_mapping, scaler


class DataWriter:
    """Save data to files."""
    
    @staticmethod
    def save_csv(X, y, filepath):
        """Save features and labels to CSV."""
        # Combine X and y
        data = np.hstack([X, y])
        np.savetxt(filepath, data, delimiter=',')
    
    @staticmethod
    def save_npz(X, y, filepath):
        """Save data to numpy compressed archive."""
        np.savez_compressed(filepath, X=X, y=y)
    
    @staticmethod
    def load_npz(filepath):
        """Load data from numpy compressed archive."""
        data = np.load(filepath)
        return data['X'], data['y']
