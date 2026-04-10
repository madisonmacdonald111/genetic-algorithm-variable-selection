"""
Unit tests for individual GA components
Tests each helper function in isolation with known inputs/outputs
"""

import pytest
import numpy as np
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from GA.GA import (
    _fit_and_predict,
    _calculate_r2_cv,
    _calculate_fitness,
    _rank_population,
    _tournament_selection,
    _crossover,
    _mutate
)

def test_linear_regression_basic():
    """Test basic linear regression fitting"""
    np.random.seed(243)
    X_train = np.random.randn(50, 3)
    y_train = 2*X_train[:, 0] + 3*X_train[:, 1] - X_train[:, 2] + np.random.randn(50)*0.1
    X_test = np.random.randn(20, 3)
    
    preds = _fit_and_predict(X_train, y_train, X_test, method="lm")
    
    assert len(preds) == 20
    assert not np.any(np.isnan(preds))


def test_elastic_net_basic():
    """Test basic elastic net fitting"""
    np.random.seed(243)
    X_train = np.random.randn(50, 3)
    y_train = 2*X_train[:, 0] + 3*X_train[:, 1] + np.random.randn(50)*0.1
    X_test = np.random.randn(20, 3)
    
    preds = _fit_and_predict(X_train, y_train, X_test, method="elasticnet")
    
    assert len(preds) == 20
    assert not np.any(np.isnan(preds))


def test_random_forest_basic():
    """Test basic random forest fitting"""
    np.random.seed(243)
    X_train = np.random.randn(50, 3)
    y_train = 2*X_train[:, 0] + 3*X_train[:, 1] + np.random.randn(50)*0.1
    X_test = np.random.randn(20, 3)
    
    preds = _fit_and_predict(X_train, y_train, X_test, method="rf")
    
    assert len(preds) == 20
    assert not np.any(np.isnan(preds))


def test_method_params_rf():
    """Test that method_params work for Random Forest"""
    np.random.seed(243)
    X_train = np.random.randn(50, 3)
    y_train = 2*X_train[:, 0] + np.random.randn(50)*0.1
    X_test = np.random.randn(20, 3)
    
    custom_params = {"n_estimators": 10, "max_depth": 5}
    preds = _fit_and_predict(X_train, y_train, X_test, method="rf", 
                            method_params=custom_params)
    
    assert len(preds) == 20
    assert not np.any(np.isnan(preds))


def test_method_params_elasticnet():
    """Test that method_params work for Elastic Net"""
    np.random.seed(243)
    X_train = np.random.randn(50, 3)
    y_train = 2*X_train[:, 0] + np.random.randn(50)*0.1
    X_test = np.random.randn(20, 3)
    
    custom_params = {"alpha": 0.1, "l1_ratio": 0.7}
    preds = _fit_and_predict(X_train, y_train, X_test, method="elasticnet",
                            method_params=custom_params)
    
    assert len(preds) == 20
    assert not np.any(np.isnan(preds))


def test_perfect_fit():
    """Test with perfectly predictable data"""
    np.random.seed(243)
    n = 100
    X = np.random.randn(n, 3)
    y = 2*X[:, 0] + 3*X[:, 1] - X[:, 2]
    
    chromosome = np.array([1, 1, 1])
    
    r2 = _calculate_r2_cv(X, y, chromosome, n_folds=5, method="lm")
    
    assert r2 > 0.95


def test_empty_chromosome():
    """Test with no features selected"""
    X = np.random.randn(50, 5)
    y = np.random.randn(50)
    chromosome = np.array([0, 0, 0, 0, 0])
    
    r2 = _calculate_r2_cv(X, y, chromosome, n_folds=5, method="lm")
    
    assert r2 == -1e10


def test_rank_ordering():
    """Test that ranks are assigned correctly"""
    fitness_scores = np.array([0.5, 0.8, 0.3, 0.9, 0.6])
    ranks = _rank_population(fitness_scores)
    
    assert ranks[2] == 1
    assert ranks[3] == 5
    assert len(ranks) == 5
    assert set(ranks) == {1, 2, 3, 4, 5}


def test_selection_returns_valid_index():
    """Test that selection returns valid index"""
    ranks = np.array([1, 3, 2, 5, 4])
    
    for _ in range(10):
        idx = _tournament_selection(ranks)
        assert 0 <= idx < len(ranks)


def test_crossover_produces_two_offspring():
    """Test that crossover produces two offspring"""
    parent1 = np.array([1, 1, 0, 0, 1])
    parent2 = np.array([0, 1, 1, 0, 0])
    
    offspring1, offspring2 = _crossover(parent1, parent2)
    
    assert len(offspring1) == len(parent1)
    assert len(offspring2) == len(parent2)


def test_mutation_preserves_length():
    """Test that mutation preserves chromosome length"""
    chromosome = np.array([1, 0, 1, 0, 1])
    mutated = _mutate(chromosome.copy(), mutation_rate=0.5)
    
    assert len(mutated) == len(chromosome)


def test_single_feature():
    """Test with only one feature"""
    X = np.random.randn(50, 1)
    y = np.random.randn(50)
    chromosome = np.array([1])
    
    r2 = _calculate_r2_cv(X, y, chromosome, n_folds=3, method="lm")
    
    assert not np.isnan(r2)


def test_small_sample_size():
    """Test with very small sample size"""
    X = np.random.randn(10, 3)
    y = np.random.randn(10)
    chromosome = np.array([1, 1, 0])
    
    r2 = _calculate_r2_cv(X, y, chromosome, n_folds=2, method="lm")
    
    assert isinstance(r2, (int, float))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])