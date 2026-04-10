"""
Demo script for genetic algorithm with linear regression, random forest, and elastic net.
Exploring different usages of GA algorithm on the provided baseball.dat dataset.
"""

import sys 
from pathlib import Path 

# Add parent directory (GA/) to Python path 
    # current file is in GA/tests/, parent is GA/
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np 
from GA import select, _calculate_r2_cv_all_features # import primary select function and r2 calculation


# Function to load the baseball data
def load_baseball_data(data_path=None):
    """
    Load baseball salary data from baseball.dat file, returning predictor matrix and response vector y.
    """
    if data_path is None: 
        
        # Data is in GA/ directory (parent of demo/)
        current_dir = Path(__file__).parent    # GA/demo/
        data_path = current_dir.parent / 'demo' / 'baseball.dat'    # GA/demo/baseball.dat

    data_path = Path(data_path)

    if not data_path.exists():
        raise FileNotFoundError(f"Could not find baseball.dat at {data_path}")

    # Load the data - SKIP header row
    data = np.loadtxt(data_path, skiprows=1)

    # First column is the response (salary), the rest are predictors 
    y = data[:,0]
    X = data[:, 1:]

    print(f"Data loaded successfully:")
    print(f"Number of samples: {X.shape[0]}")
    print(f"Number of predictors: {X.shape[1]}")
    print(f"Response variable (salary) range: [{y.min():.2f}, {y.max():.2f}]")
    print() 

    return X, y 

# Demo 1: Run with no penalty
def demo_basic_run():
    """
    Test the GA with default settings (no penalty)
    """
    print("="*70)
    print("Demo 1: Basic GA run (no penalty)")
    print("="*70)

    X, y = load_baseball_data()

    # Run the genetic algorithm with penalty=0 (no sparsity penalty) 
    result = select(X, y, penalty=0)

    # Display results 
    print(f"Number of features selected: {len(result['selected'])}")
    print(f"Selected feature indices: {result['selected']}")
    print(f"Cross-validated R-squared: {result['R2']:.4f}")
    print(f"Penalized R-squared: {result['R2pen']:.4f}")
    print()

    return result 

# Demo 2: Run with penalty to encourage sparsity 
def demo_with_penalty(): 
    """
    Test the GA with penalty to encourage fewer features
    """
    print("="*70)
    print("Demo 2: GA run with penalty (lambda = 0.05)")
    print("="*70)

    X, y = load_baseball_data()

    # Run with penalty to encourage sparse feature selection
    result = select(X, y, penalty=0.05)

    # Display results 
    print(f"Number of features selected: {len(result['selected'])}")
    print(f"Selected feature indices: {result['selected']}")
    print(f"Cross-validated R-squared: {result['R2']:.4f}")
    print(f"Penalized R-squared: {result['R2pen']:.4f}")
    print()

    return result

# Demo 3: Compare different penalty values 
def demo_penalty_comparison(): 
    """
    Compare results across different penalty values
    """
    print("="*70)
    print("Demo 3: Comparing different penalty values")
    print("="*70)

    X, y = load_baseball_data()

    # Test multiple penalty values to observe sparsity-performance tradeoff
    penalties = [0, 0.01, 0.05, 0.1]
    results = []

    # Run GA for each penalty value
    for penalty in penalties: 
        print(f"\nRunning with penalty = {penalty}:")
        result = select(X, y, penalty=penalty)
        results.append(result)

        print(f"\tFeatures selected: {len(result['selected'])}")
        print(f"\tR-squared: {result['R2']:.4f}")
        print(f"\tPenalized R-squared: {result['R2pen']:.4f}")
    
    # Print summary table showing tradeoff between sparsity and performance
    print("\n" + "=" * 70)
    print("Summary Table for Linear Regression")
    print("="*70)
    print(f"{'Penalty':<10} {'# Features':<12} {'R-squared':<10} {'Penalized R-squared':<10}")
    print("-" * 70)

    # Print each result in table format
    for i in range(len(penalties)):
        penalty = penalties[i]
        result = results[i]
        num_features = len(result['selected'])
        r2 = result['R2']
        r2pen = result['R2pen']

        print(f"{penalty:<10.2f} {num_features:<12} {r2:<10.4f} {r2pen:<10.4f}")
    
    print()

    return results

# Demo 4: Multiple runs to check consitency: 
def demo_consistency():
    """
    Run the GA multiple times to check if results are consistent 
    """
    print("="*70)
    print("Demo 4: Consistency for Linear Regression (5 runs with penalty = 0.05)")
    print("="*70)

    X,y = load_baseball_data()

    n_runs = 5
    results = []

    # Run GA multiple times with identical parameters
    for run in range(n_runs):
        print(f"Run {run+1}:", end=" ")
        result = select(X, y, penalty=0.05)
        results.append(result)
        print(f"Selected {len(result['selected'])} features, R-squared = {result['R2']:.4f}")
    
    # Analyze consistency across runs 
    print("\nConsistency Analysis:")
    r2_values = [r['R2'] for r in results]
    n_features = [len(r['selected']) for r in results]

    # Calculate mean and standard deviation to measure stability
    print(f"\tR-squared mean: {np.mean(r2_values):.4f}, std: {np.std(r2_values):.4f}")
    print(f"\tFeatures mean: {np.mean(n_features):.1f}, std: {np.std(n_features):.2f}")
    print()

    return results

# Demo 5: Using Random Forest as the model
def demo_random_forest():
    """Test GA with Random Forest (full dataset)"""
    print("="*70)
    print("Demo 5: GA with Random Forest (full dataset)")
    print("="*70)
    
    X, y = load_baseball_data()   # <-- now using all rows, no slicing

    # Run GA with Random Forest as the underlying model
    # RF already performs feature selection through splits
    result = select(
        X, y,
        penalty=0.05,
        method="rf"
    )
    
    print(f"Features selected: {len(result['selected'])}")
    print(f"R-squared: {result['R2']:.4f}")
    print()
    
    return result

# Demo 6: Using ElasticNet as the model
def demo_elasticnet():
    """Test GA with ElasticNet"""
    print("="*70)
    print("Demo 6: GA with ElasticNet")
    print("="*70)
    
    X, y = load_baseball_data()
    
    # Run GA with ElasticNet, which already has regularization
    result = select(X, y, penalty=0.05, method="elasticnet")
    
    print(f"Features selected: {len(result['selected'])}")
    print(f"R-squared: {result['R2']:.4f}")
    print()
    return result

# Demo 7: Overfitting check - Compare GA subset vs. all features
def demo_overfitting_check(cached_results=None):
    """
    Compare GA-selected features vs using all features
    for lm, rf, elasticnet. 
    Uses cached results if provided to avoid redundant computation.
    """
    print("=" * 70)
    print("Demo 7: Overfitting Check for All Three Models - GA Subset vs. All Features")
    print("=" * 70)

    X, y = load_baseball_data()
    penalty = 0.05
    methods = ["lm", "rf", "elasticnet"]

    print(f"\nComparing performance with penalty = {penalty}\n")

    results = {}

    for method in methods:
        print(f"\n{method.upper()}:")
        print("-" * 40)

        # Option 1: GA subset
        if cached_results and method in cached_results:
            print(" Using cached GA result...")
            ga_result = cached_results[method]
        else:
            print(" Running GA to select subset...")
            ga_result = select(X, y, penalty=penalty, method=method)
        ga_features = len(ga_result["selected"])
        ga_r2 = ga_result["R2"]

        print(f" GA selected {ga_features} features")
        print(f" GA R² = {ga_r2:.4f}")

        # Option 2: Use all features without GA selection
        print(" Testing with ALL features (no GA)...")
        all_r2 = _calculate_r2_cv_all_features(X, y, method, n_folds=10)
        print(f" All features R² = {all_r2:.4f}")

        # Calculate and interpret the difference
        diff = ga_r2 - all_r2
        print(f" Difference (GA - All): {diff:+.4f}")

        # Provide interpretation based on difference magnitude
        if diff > 0.01:
            print(f" GA helps! (improves R² by {diff:.4f})")
        elif diff < -0.01:
            print(f" GA does not help! (reduces R² by {-diff:.4f})")
        else:
            print(" ≈ No significant difference")

        # Store results for summary table
        results[method] = {
            "ga_features": ga_features,
            "ga_r2": ga_r2,
            "all_r2": all_r2,
            "difference": diff,
        }

    # Print summary table comparing all methods
    print("\n" + "=" * 70)
    print("Summary: GA Subset vs. All Features")
    print("=" * 70)
    print(f"{'Method':<15} {'GA Features':<12} {'GA R²':<10} {'All R²':<10} {'Difference':<12}")
    print("-" * 70)

    for method, res in results.items():
        print(
            f"{method.upper():<15} {res['ga_features']:<12} "
            f"{res['ga_r2']:<10.4f} {res['all_r2']:<10.4f} {res['difference']:<+12.4f}"
        )

    print()
    return results

# Main execution 
if __name__ == "__main__":
    print("\n" + "="*90)
    print("Genetic Algorithm Demos with Linear Regression (Demo 1-4), Random Forest, and Elastic Net")
    print("="*90)
    print()

    # Run all demos 
    try: 
        # Demo 1: Basic run
        result1 = demo_basic_run()

        # Demo 2: With penalty 
        result2 = demo_with_penalty()

        # Demo 3: Penalty comparison 
        result3 = demo_penalty_comparison()

        # Demo 4: Consistency 
        result4 = demo_consistency()

        # Demo 5: Random Forest
        result5 = demo_random_forest()

        # Demo 6: ElasticNet
        result6 = demo_elasticnet()

        # Cache results with penalty=0.05 from previous demos
        # This avoids re-running the GA for Demo 7 (saves time)
        cached_results = {
            "lm": result2,          # From demo 2
            "rf": result5,          # From demo 5
            "elasticnet": result6   # From demo 6
        }

        # Demo 7: Overfitting check (GA subset vs all features)
        result7 = demo_overfitting_check(cached_results=cached_results)

        print("="*70)
        print("All demos completed successfully!")
        print("="*70)

    except Exception as e: 
        print(f"\n ERROR: {e}")


