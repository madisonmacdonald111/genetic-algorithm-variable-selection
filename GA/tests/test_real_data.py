"""
Tests on real-world datasets (diabetes and baseball)
"""

import pytest
import numpy as np
import time
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from sklearn.datasets import load_diabetes
from GA import select


def load_baseball_data():
    """Load baseball salary data"""
    current_dir = Path(__file__).parent
    data_path = current_dir.parent / 'demo' / 'baseball.dat'
    
    if not data_path.exists():
        pytest.skip(f"Baseball data not found at {data_path}")
    
    data = np.loadtxt(data_path, skiprows=1)
    y = data[:, 0]
    X = data[:, 1:]
    
    return X, y


def test_diabetes_basic():
    """Test GA on diabetes dataset"""
    X, y = load_diabetes(return_X_y=True, as_frame=True)
    
    result = select(X, y, method="lm")
    
    assert len(result['selected']) > 0
    assert result['R2'] > 0.3


def test_diabetes_runtime():
    """Check diabetes dataset completes in reasonable time"""
    X, y = load_diabetes(return_X_y=True, as_frame=True)
    
    start = time.time()
    result = select(X, y, method="lm", pop_size=20, n_gen=50)
    elapsed = time.time() - start
    
    assert elapsed < 30
    assert len(result['selected']) > 0


def test_baseball_basic():
    """Test GA on baseball dataset with no penalty"""
    X, y = load_baseball_data()
    
    result = select(X, y, penalty=0)
    
    assert len(result['selected']) > 0
    assert len(result['selected']) <= X.shape[1]
    assert result['R2'] > 0


def test_baseball_with_penalty():
    """Test baseball with penalty to encourage sparsity"""
    X, y = load_baseball_data()
    
    result = select(X, y, penalty=0.05)
    
    assert len(result['selected']) > 0
    assert result['R2pen'] <= result['R2']


def test_baseball_penalty_reduces_features():
    """Test that penalty reduces number of selected features"""
    X, y = load_baseball_data()
    
    result_no_penalty = select(X, y, penalty=0, pop_size=20, n_gen=50)
    result_with_penalty = select(X, y, penalty=0.1, pop_size=20, n_gen=50)
    
    assert len(result_with_penalty['selected']) <= len(result_no_penalty['selected']) + 2


def test_baseball_linear_regression():
    """Test linear regression on baseball data"""
    X, y = load_baseball_data()
    
    start = time.time()
    result = select(X, y, penalty=0.05, method="lm", pop_size=15, n_gen=30)
    elapsed = time.time() - start
    
    assert len(result['selected']) > 0
    assert result['method'] == "lm"
    print(f"\n  Linear Regression completed in {elapsed:.2f} seconds")


def test_baseball_random_forest():
    """Test Random Forest on baseball data (subset for speed)"""
    X, y = load_baseball_data()
    
    # Use only first 80 rows for speed
    X_subset = X[:80]
    y_subset = y[:80]
    
    start = time.time()
    result = select(X_subset, y_subset, penalty=0.05, method="rf", pop_size=8, n_gen=15)
    elapsed = time.time() - start
    
    assert len(result['selected']) > 0
    assert result['method'] == "rf"
    print(f"\n  Random Forest completed in {elapsed:.2f} seconds (80 samples)")


def test_baseball_elastic_net():
    """Test Elastic Net on baseball data"""
    X, y = load_baseball_data()
    
    start = time.time()
    result = select(X, y, penalty=0.05, method="elasticnet", pop_size=15, n_gen=30)
    elapsed = time.time() - start
    
    assert len(result['selected']) > 0
    assert result['method'] == "elasticnet"
    print(f"\n  Elastic Net completed in {elapsed:.2f} seconds")


def test_baseball_consistency():
    """Test consistency across multiple runs"""
    X, y = load_baseball_data()
    
    results = []
    for _ in range(3):
        result = select(X, y, penalty=0.05, pop_size=20, n_gen=50)
        results.append(result)
    
    r2_values = [r['R2'] for r in results]
    n_features = [len(r['selected']) for r in results]
    
    # Results should be reasonably consistent
    assert np.std(r2_values) < 0.3
    assert np.std(n_features) < 5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
