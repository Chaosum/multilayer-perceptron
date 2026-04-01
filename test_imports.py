#!/usr/bin/env python3
"""Test script to verify project structure."""

import sys
sys.path.insert(0, '.')

try:
    print("Testing imports...")
    
    print("  Importing numpy...")
    import numpy
    print("  ✓ numpy imported")
    
    print("  Importing model components...")
    from src.model.activations import get_activation
    print("  ✓ activations imported")
    
    from src.model.layer import DenseLayer
    print("  ✓ DenseLayer imported")
    
    from src.model.network import NeuralNetwork
    print("  ✓ NeuralNetwork imported")
    
    from src.training.losses import get_loss
    print("  ✓ losses imported")
    
    from src.training.trainer import Trainer
    print("  ✓ Trainer imported")
    
    from src.utils.data_loader import DataLoader
    print("  ✓ DataLoader imported")
    
    print("\n✓ All imports successful!")
    
    # Test basic functionality
    print("\nCreating a simple network...")
    model = NeuralNetwork()
    model.add_layer(input_size=5, output_size=3, activation='relu')
    model.add_layer(input_size=3, output_size=1, activation='sigmoid')
    
    print("✓ Network created successfully")
    model.get_summary()
    
    # Test forward pass
    print("\nTesting forward pass...")
    X_test = numpy.random.randn(10, 5)
    y_pred = model.forward(X_test)
    print(f"✓ Forward pass successful! Output shape: {y_pred.shape}")
    
    print("\n✓✓✓ ALL TESTS PASSED! ✓✓✓")
    
except Exception as e:
    print(f"\n✗ Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
