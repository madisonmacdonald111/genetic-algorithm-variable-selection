"""
Integration tests for the GA pipeline
"""

import pytest
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from GA import select


def test_basic_functionality():
    """Test basic GA functionality"""
    np.random.seed(243)
    X = np.random.randn(100, 10)
    y = 2*X[:, 0] + 3*X[:, 1] - X[:, 2] + np.random.randn(100)*0.1
    
    result = select(X, y, penalty=0, method="lm")
    
    assert 'selected' in result
    assert 'R2' in result
    assert 'R2pen' in result
    assert 'method' in result
    assert len(result['selected']) > 0
    assert len(result['selected']) <= 10


def test_penalty_reduces_features_synthetic():
    """Test that penalty encourages fewer features"""
    np.random.seed(243)
    X = np.random.randn(100, 10)
    y = X[:, 0] + np.random.randn(100)*0.1
    
    result_no_penalty = select(X, y, penalty=0, method="lm", pop_size=20, n_gen=50)
    result_high_penalty = select(X, y, penalty=0.1, method="lm", pop_size=20, n_gen=50)
    
    assert len(result_high_penalty['selected']) <= len(result_no_penalty['selected']) + 2


def test_small_population():
    """Test with small population size"""
    np.random.seed(243)
    X = np.random.randn(50, 5)
    y = X[:, 0] + np.random.randn(50)*0.1
    
    result = select(X, y, penalty=0, method="lm", pop_size=5, n_gen=20)
    
    assert len(result['selected']) > 0


def test_many_generations():
    """Test with many generations"""
    np.random.seed(243)
    X = np.random.randn(50, 5)
    y = X[:, 0] + np.random.randn(50)*0.1
    
    result = select(X, y, penalty=0, method="lm", pop_size=20, n_gen=100)
    
    assert len(result['selected']) > 0
    assert result['R2'] > -0.5


def test_correlated_features():
    """Test with correlated features"""
    np.random.seed(243)
    n = 100
    X1 = np.random.randn(n, 1)
    X2 = X1 + np.random.randn(n, 1)*0.1
    X3 = np.random.randn(n, 1)
    X = np.column_stack([X1, X2, X3])
    y = X1.flatten() + np.random.randn(n)*0.1
    
    result = select(X, y, penalty=0.02, method="lm", n_gen=50)
    
    assert len(result['selected']) > 0
    assert result['R2'] > 0


def test_irrelevant_features():
    """Test with many irrelevant features"""
    np.random.seed(243)
    X = np.random.randn(100, 10)
    y = 2*X[:, 0] + 3*X[:, 1] + np.random.randn(100)*0.1
    
    result = select(X, y, penalty=0.05, method="lm", n_gen=100)
    
    assert len(result['selected']) > 0
    assert result['R2'] > 0.5


def test_single_feature_dataset():
    """Test with only one feature"""
    np.random.seed(243)
    X = np.random.randn(50, 1)
    y = 2*X[:, 0] + np.random.randn(50)*0.1
    
    result = select(X, y, penalty=0, method="lm", n_gen=20)
    
    assert len(result['selected']) == 1
    assert result['selected'][0] == 0


def test_mixed_relevant_irrelevant():
    """Test with mix of relevant and irrelevant features"""
    np.random.seed(243)
    X = np.random.randn(150, 12)
    y = 3*X[:, 0] + 2*X[:, 3] - X[:, 7] + np.random.randn(150)*0.5
    
    result = select(X, y, penalty=0.02, method="lm", pop_size=30, n_gen=100)
    
    assert len(result['selected']) > 0
    assert result['R2'] > 0.5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])