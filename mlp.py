#!/usr/bin/env python3
"""Entry point for the multilayer perceptron project."""

import sys
import os

# Add src directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.main import main

if __name__ == '__main__':
    main()
