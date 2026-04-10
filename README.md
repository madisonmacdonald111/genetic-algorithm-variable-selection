# GA: Genetic Algorithm for Variable Selection 
### Madison MacDonald, Sonya Kiskachi, and Sharazad Ali

![Python Version](https://img.shields.io/badge/python-3.8%2B-blue)
![License](https://img.shields.io/badge/license-BSD%203--Clause-green)

A Python package implementing genetic algorithms for variable selection in predictive modeling. 

## Overview 

GA implements a genetic algorithm for variable selection that: 
- Selects optimal feature subsets for predictive models
- Supports multiple prediction methods (included examples: Linear Regression, Random Forest, ElasticNet)
- Uses cross-validated $R^2$ as the fitness metric
- Includes penalty parameters for controlling model sparsity
- Provides reproducible results with configurable hyperparameters

## Repository Structure

```
GA/
├── demo/
│   ├── baseball.dat          # Dataset for demonstrations
│   └── demo_baseball.py      # Comprehensive demo script (7 demos)
├── tests/
│   ├── __init__.py           # Test package initialization
│   ├── assess.py             # Assessment utilities
│   ├── setdata.py            # Data setup for testing
│   ├── test_integration.py   # Integration tests
│   ├── test_real_data.py     # Real-world data tests
│   └── test_unit.py          # Unit tests for individual functions
├── GA.py                     # Core genetic algorithm implementation
├── __init__.py               # Package initialization
├── .gitignore                # Git ignore rules
├── LICENSE                   # License information
└── README.md                 # Project documentation
```

### Key Files

- **`GA.py`**: Main module containing the `select()` function and all GA logic
- **`demo_baseball.py`**: Seven demonstrations showing GA usage with different models and parameters
- **`baseball.dat`**: Baseball salary dataset used for demonstrations
- **`test_*.py`**: Comprehensive test suite including unit, integration, and real-data tests 

## Installation 

### From GitHub (development version) 
```bash
git clone https://github.berkeley.edu/sonyak/GA-dev.git
cd GA-dev
pip install -e .
```

### Requirements 

**Core dependencies:**
- Python 3.8+
- Numpy >= 1.20

**For alternative prediction methods:**
- scikit-learn >= 1.0 (for Random Forest and ElasticNet)

**Note:** Basic linear regression (`method="lm"`) only requires NumPy.

- **Flexible penalty system**
  - Fitness is defined as: **fitness = $R^2_{CV} - \lambda \cdot$ (fraction_selected)**
    - where **penalty = $\lambda$** and **fraction_selected** is the fraction of predictors included. 

- **Vectorized operations**
  - Vectorized mutation  
  - Vectorized handling of empty chromosomes  
  - Efficient cross-validation indexing  

- **Customizable GA parameters**
  - `pop_size` (population size)
  - `n_gen` (number of generations)
  - `mutation_rate` (per-gene mutation probability)
  - `n_folds` (number of CV folds)

- **Cross-validation built-in**
  - Default **10-fold CV** for robust performance estimates

- **Reproducible results**
  - Seeds controlled via model parameters (e.g. `random_state`)

## Algorithm Overview

Our genetic algorithm optimizes feature selection by evolving a population of candidate feature subsets over multiple generations, balancing predictive performance with model sparsity.

### Genetic Algorithm Process

1. **Initialization:** Generate a random population of binary chromosomes, where each chromosome represents a feature subset
2. **Fitness Evaluation:** Calculate cross-validated R² for each chromosome, with optional penalty term to encourage sparsity
3. **Selection:** Use tournament selection to choose parents based on fitness ranks
4. **Crossover:** Combine parent chromosomes using single-point crossover to create offspring
5. **Mutation:** Randomly flip genes (features) to maintain population diversity
6. **Replacement:** New generation replaces the old population
7. **Repeat:** Iterate steps 2-6 for the specified number of generations

The algorithm returns the best-performing feature subset and its cross-validated R².

## Usage

### Important: Default Parameters

**Note:** The default hyperparameters in `GA.py` are optimized for **fast testing** to keep tests running quickly. For production use or real-world analysis, we recommend adjusting these parameters (see examples below and `demo/demo_baseball.py`).

### Linear Regression (`method="lm"`)

Linear regression has **no built-in feature selection or regularization**, which makes it the clearest setting to see the impact of the genetic algorithm.  
Because OLS includes *all* predictors, the GA + penalty term helps enforce **sparsity**, prevent overfitting, and improve interpretability.

```python
from GA import select

# Simple feature selection with linear regression
result = select(X, y, penalty=0.05, method="lm")
print(f"Selected {len(result['selected'])} features:", result["selected"])
print("R²:", result["R2"])
```

### Random Forest (`method="rf"`)

Random Forest already performs implicit feature selection through tree splits.  
We include it to evaluate how GA behaves with a model that is naturally robust to irrelevant predictors.  
The penalty often has less effect here, but GA can still reduce redundancy and improve computational efficiency by choosing a smaller subset.

**Basic usage:**
```python
from GA import select

# Feature selection with Random Forest
result = select(X, y, penalty=0.05, method="rf")
print(f"Selected {len(result['selected'])} features:", result["selected"])
print("R²:", result["R2"])
```

**Recommended parameters for real-data:**
```python
from GA import select

result = select(
    X, y,
    penalty=0.05,
    method="rf",
    method_params={
        "n_estimators": 100,       # More trees (default: 10)
        "max_depth": 15,           # Deeper trees (default: 5)
        "min_samples_split": 5,    # More flexible (default: 20)
        "random_state": 243,
    },
)
print(f"Selected {len(result['selected'])} features:", result["selected"])
print("R²:", result["R2"])
```

### Elastic Net (`method="elasticnet"`)

Elastic Net includes both L1 and L2 penalties, meaning the model can already shrink or eliminate coefficients.  
Comparing Elastic Net to GA-based selection highlights when GA provides value beyond classical regularization—particularly when feature interactions or nonlinear effects matter.

**Basic usage:**
```python
from GA import select

result = select(X, y, penalty=0.05, method="elasticnet")
print(f"Selected {len(result['selected'])} features:", result["selected"])
print("R²:", result["R2"])
```

**Recommended parameters for real-data:**
```python
# Standard regularization
result = select(
    X, y,
    penalty=0.05,
    method="elasticnet",
    method_params={
        "alpha": 0.1,      # Regularization strength (default: 0.01)
        "l1_ratio": 0.7    # L1/L2 mix (default: 0.5)
    }
)

# For high-dimensional data (p >> n)
result = select(
    X, y,
    penalty=0.05,
    method="elasticnet",
    method_params={
        "alpha": 1.0,      # Strong regularization
        "l1_ratio": 0.9    # Heavy L1 for sparsity
    }
)
print(f"Selected {len(result['selected'])} features:", result["selected"])
print("R²:", result["R2"])
```

### Adjusting GA Parameters

Users can tune GA settings to balance runtime vs. search depth.  
Larger populations and more generations increase exploration but require more computation.

```python
from GA import select

result = select(
    X, y,
    penalty=0.05,
    pop_size=50,        # Larger population (default: 20)
    n_gen=200,          # More generations (default: 100)
    mutation_rate=0.02, # Higher exploration (default: 0.01)
)
print(f"Selected {len(result['selected'])} features:", result["selected"])
print("R²:", result["R2"])
```
**Parameter trade-offs:**
- **`pop_size`**: Larger = more diverse solutions, but slower per generation
- **`n_gen`**: More = better convergence, but longer runtime  
- **`mutation_rate`**: Higher = more exploration, may slow convergence
- **`penalty`**: Higher = fewer features selected, more interpretable models

## Example: Baseball Salary Prediction 

We demonstrate the package on a baseball salary dataset (337 players, 27 predictors). 

### Dataset 
- **Response:** Player salary
- **Predictors:** 27 baseball statistics (batting average, home runs, RBIs, etc.)
- **Goal:** Find the most predictive subset of statistics

## Results Summary

**Runtime Warning:** The demo script uses different parameters (more estimators, deeper trees, 10-fold CV) for realistic results. Running this script will take approximately **15-20 minutes** to complete all 7 demos. Run at your own discretion. We've included the demo results for your reference below. 

Run the demonstration script to see the package in action:
```bash
cd GA-dev/GA/demo
python demo_baseball.py
```
Each demo prints results to show how the package works on the baseball dataset. For complete demo code and additional results, see `demo/demo_baseball.py`

### Demo 1: Basic GA Run (No Penalty)
- Without a penalty term, the GA selects most or all features, achieving high R² but no sparsity benefit.

**Demo 1 Results:**
```
======================================================================
Demo 1: Basic GA run (no penalty)
======================================================================
Data loaded successfully:
Number of samples: 337
Number of predictors: 27
Response variable (salary) range: [109.00, 6100.00]

Number of features selected: 11
Selected feature indices: [ 1  2  6  7  9 10 12 13 22 23 24]
Cross-validated R-squared: 0.6747
Penalized R-squared: 0.6747
```

***Interpretation of Demo 1 Results:*** With no penalty ($\lambda = 0$), the GA selected 11 out of 27 features (41%), achieving $R^2 = 0.6747$. **This $R^2$ of 0.675 indicates that the selected features explain approximately 68% of the variance in player salaries. This is a moderately strong predictive performance for observational data with inherent noise in, for example, salary negotiations and market factors.** More specifically, the **selected features in Demo 1** include: core batting statistics (average, on-base percentage, triples, home runs, walks), defensive metrics (errors, and several per-error ratios), strikeouts, and contract status (free agent indicator). Moreover, since there's no penalty, $R^2$ and penalized $R^2$ are identical. Overall, the algorithm balanced predictive performance without constraint on model complexity. In sum, what stands out about this **baseline** is that the algorithm naturally cut the feature set by more than half (from 27 down to 11) without being forced to. This tells us many of the original 27 predictors are probably redundant, i.e., they're measuring similar things in different ways.

### Demo 2: GA with Penalty (λ = 0.05)
- Adding a penalty encourages the GA to select fewer features while maintaining competitive R², demonstrating the sparsity-performance tradeoff.

**Demo 2 Results:**
```
======================================================================
Demo 2: GA run with penalty (lambda = 0.05)
======================================================================
Data loaded successfully:
Number of samples: 337
Number of predictors: 27
Response variable (salary) range: [109.00, 6100.00]

Number of features selected: 7
Selected feature indices: [ 6  7  9 10 12 13 24]
Cross-validated R-squared: 0.6692
Penalized R-squared: 0.6562
```

***Interpretation of Demo 2 Results:*** With penalty $\lambda = 0.05$, the GA selected only 7 of 27 features (26%), achieving $R^2 = 0.6692$. This is only $0.0055$ lower than Demo 1, even though it's using 4 fewer features. **Thus, the sparsity-performance tradeoff demonstrated here is excellent: the model keeps 99% of the predictive accuracy while cutting model complexity by 36%**. More specifically, the **selected features in Demo 2** include: triples, home runs, walks, strikeouts, errors, free agent status, and strikeouts-per-error ratio. This time, the algorithm  dropped batting average and on-base percentage (typically considered fundamental statistics) while retaining power metrics (triples, home runs), plate discipline indicators (walks, strikeouts), and defensive/contract variables. Moreover, the penalized $R^2 (0.6562)$ is lower than the raw $R^2$ due to the penalty term, reflecting algorithm's explicit optimization target. All in all, these results suggest that a small, interpretable subset of predictors, emphasizing power, patience, and contract status, nearly matches the performance of larger feature sets.   

### Demo 3: Penalty Comparison
- Comparing penalties of 0, 0.01, 0.05, and 0.1 shows how increasing λ reduces the number of selected features while gradually decreasing R², helping identify the optimal balance.

**Demo 3 Results:**
```
======================================================================
Demo 3: Comparing different penalty values
======================================================================
Data loaded successfully:
Number of samples: 337
Number of predictors: 27
Response variable (salary) range: [109.00, 6100.00]

Running with penalty = 0:
        Features selected: 10
        R-squared: 0.6618
        Penalized R-squared: 0.6618

Running with penalty = 0.01:
        Features selected: 9
        R-squared: 0.6753
        Penalized R-squared: 0.6719

Running with penalty = 0.05:
        Features selected: 6
        R-squared: 0.6682
        Penalized R-squared: 0.6571

Running with penalty = 0.1:
        Features selected: 7
        R-squared: 0.6691
        Penalized R-squared: 0.6432

======================================================================
Summary Table for Linear Regression
======================================================================
Penalty    # Features   R-squared  Penalized R-squared
----------------------------------------------------------------------
0.00       10           0.6618     0.6618    
0.01       9            0.6753     0.6719    
0.05       6            0.6682     0.6571    
0.10       7            0.6691     0.6432   
```

***Interpretation of Demo 3 Results:*** Looking at these four penalty values side-by-side, we can see the tradeoff between model simplicity and prediction accuracy. **The $\lambda = 0.01$ stands out as achieving the highest raw $R^2$ (0.6753) with 9 features, outperforming even the no-penalty baseline, suggesting that a bit of regularization actually helped here, probably by keeping the model from overfitting** Moreover, as penalty increases the model becomes sparser: $\lambda = 0.05$ selects just 6 features ($R^2 = 0.6682$), while $\lambda = 0.1$ selects 7 features ($R^2 = 0.6691$). Additionally, the raw $R^2$ values remain quite stable across all four penalties (ranging only 0.6618–0.6753). This narrow range suggests a lot of the 27 original features aren't adding much new information. However, penalized $R^2$ decreases substantially with higher $\lambda$ (from 0.6719 at $\lambda = 0.01$ to 0.6432 at $\lambda = 0.1$). This is expected since we're deliberately penalizing complexity. **Overall, for this dataset $\lambda = 0.01$ offers the best overall balance: highest predictive performance with minimal features (9), while $\lambda = 0.05$ provides maximum sparsity (6 features) with only a 1% reduction in $R^2$**. Therefore, the choice between these depends on whether model simplicity/interpretability or predictive accuracy of the model is prioritized.

### Demo 4: Consistency Check
- Running the GA 5 times with the same parameters reveals whether the algorithm converges to similar feature subsets and R² values, indicating stability and reproducibility.

**Demo 4 Results:**
```
======================================================================
Demo 4: Consistency for Linear Regression (5 runs with penalty = 0.05)
======================================================================
Data loaded successfully:
Number of samples: 337
Number of predictors: 27
Response variable (salary) range: [109.00, 6100.00]

Run 1: Selected 6 features, R-squared = 0.6729
Run 2: Selected 7 features, R-squared = 0.6711
Run 3: Selected 7 features, R-squared = 0.6738
Run 4: Selected 7 features, R-squared = 0.6696
Run 5: Selected 6 features, R-squared = 0.6696

Consistency Analysis:
        R-squared mean: 0.6714, std: 0.0017
        Features mean: 6.6, std: 0.49
```

***Interpretation of Demo 4 Results:*** 
Even though genetic algorithms have randomness built in, running this five times gave us pretty consistent results. **The $R^2$ values cluster tightly around a mean of 0.6714 with a standard deviation of just 0.0017, i.e., a coefficient of variation of only 0.25%, with all five runs landing within $\pm 0.002$ of the average**. Overall, this indicates that the algorithm reliably converges to solutions with nearly the same predictive power. Additionally, feature count is similarly consistent: the mean of 6.6 features with standard deviation of 0.49 shows that runs consistently selected either 6 or 7 features (with three runs selecting 7 and two selecting 6). That's not much variation at all. The algorithm seems to be zeroing in on a specific part of the solution space instead of just bouncing around to random local optima. In other words, **the low variance  confirms that users can expect reproducible results without needing multiple runs for validation**, making the GA dependable for real-world feature selection tasks. Finally, the fact that some runs picked 6 features while others picked 7 probably just means there are a few different feature subsets that work about equally well. That's pretty normal when you're dealing with correlated predictors, i.e., swap one for another and you get similar performance.

### Demo 5: GA with Random Forest
Testing GA with Random Forest demonstrates how the algorithm performs with a model that already has implicit feature selection through tree splits, revealing whether GA provides additional value beyond RF's built-in capabilities.

**Demo 5 Results:**
```
======================================================================
Demo 5: GA with Random Forest (full dataset)
======================================================================
Data loaded successfully:
Number of samples: 337
Number of predictors: 27
Response variable (salary) range: [109.00, 6100.00]

Features selected: 5
R-squared: 0.7060
```

***Interpretation of Demo 5 Results:*** Random Forest gave us the sparsest model so far, just 5 features, but also the best performance at $R^2 = 0.7060$. **That's the highest we've seen in any of these demos**. What makes this interesting is that Random Forest already does its own feature selection when it builds trees and decides which variables to split on. So the GA adding another layer of selection on top actually helped instead of being redundant. Going from 27 features down to 5 is an 81% cut in complexity, and we're still explaining about 71% of the variance in salaries. Thus, **Random Forest is beating linear regression here (which got $R^2 = 0.6692$ in Demo 2)**, probably because it can pick up on nonlinear patterns and interactions that linear models miss. For instance, multiplicative relationships such as power stats mattering more when a player gets lots of playing time. Overall, the fact that we got such high accuracy from only 5 features shows that when you give Random Forest the right variables to work with, its ensemble approach really shines. This does, however, go against the usual thinking that models with built-in regularization don't need extra feature selection. Although, it turns out GA and Random Forest regularize in different ways that actually complement each other instead of overlapping. We'll dig into this further in Demo 7. 

### Demo 6: GA with ElasticNet
ElasticNet already includes L1 and L2 regularization for feature shrinkage, so testing GA with this method shows whether explicit feature selection via GA complements or duplicates the model's built-in regularization.

**Demo 6 Results:**
```
======================================================================
Demo 6: GA with ElasticNet
======================================================================
Data loaded successfully:
Number of samples: 337
Number of predictors: 27
Response variable (salary) range: [109.00, 6100.00]

Features selected: 7
R-squared: 0.6753
```

***Interpretation of Demo 6 Results:*** This time with ElasticNet, the GA selected 7 features and achieved $R^2 = 0.6753$, performance nearly identical to the linear regression result from Demo 3 ($R^2 = 0.6753$ with 9 features). **This demonstrates that combining GA's explicit feature selection with ElasticNet's built-in regularization seems to work well**. You get comparable accuracy but with a tighter feature set. Moreover, ElasticNet already has L1 and L2 penalties that shrink coefficients and do a kind of soft feature selection. Even with that, the GA still cut things down from 27 features to just 7 (a 74% reduction) without hurting performance. Additionally, the fact that ElasticNet and linear regression both landed at $R^2 = 0.6753$ is telling. For this salary data, it looks like picking the right features matters more than which regression method you use. That said, ElasticNet got there with 7 features instead of 9, so it's a bit more efficient. **Overall, what seems to be happening is GA does "hard" selection (a feature is either in or out), while ElasticNet does "soft" selection (it shrinks coefficients but doesn't necessarily zero them out completely). These two approaches work differently enough that combining them gives you models that are both sparse and well-regularized.** We will compare these approaches more in Demo 7. 

### Demo 7: Overfitting Check and Comparison Across ALL Models
This demo evaluates whether GA-selected feature subsets outperform using all 27 features for each method (Linear Regression, Random Forest, ElasticNet). It answers two key questions: (1) Does GA reduce overfitting by selecting sparser subsets that generalize better? and (2) How do the three methods compare to each other both with GA selection and without? The summary table reveals patterns across methods, showing which modeling approaches benefit most from GA-based feature selection.

**Demo 7 Results:**
```
======================================================================
Demo 7: Overfitting Check for All Three Models - GA Subset vs. All Features
======================================================================
Data loaded successfully:
Number of samples: 337
Number of predictors: 27
Response variable (salary) range: [109.00, 6100.00]

Comparing performance with penalty = 0.05

LM:
----------------------------------------
 Using cached GA result...
 GA selected 7 features
 GA R² = 0.6692
 Testing with ALL features (no GA)...
 All features R² = 0.6316
 Difference (GA - All): +0.0376
 GA helps! (improves R² by 0.0376)

RF:
----------------------------------------
 Using cached GA result...
 GA selected 5 features
 GA R² = 0.7060
 Testing with ALL features (no GA)...
 All features R² = 0.6476
 Difference (GA - All): +0.0584
 GA helps! (improves R² by 0.0584)

ELASTICNET:
----------------------------------------
 Using cached GA result...
 GA selected 7 features
 GA R² = 0.6753
 Testing with ALL features (no GA)...
 All features R² = 0.6400
 Difference (GA - All): +0.0354
 GA helps! (improves R² by 0.0354)

======================================================================
Summary: GA Subset vs. All Features
======================================================================
Method          GA Features  GA R²      All R²     Difference  
----------------------------------------------------------------------
LM              7            0.6692     0.6316     +0.0376     
RF              5            0.7060     0.6476     +0.0584     
ELASTICNET      7            0.6753     0.6400     +0.0354  
```

***Interpretation of Demo 7 Results:*** This comparison directly tests whether GA-based feature selection improves performance compared to using all 27 features. The results show that GA helps across all three methods, linear regression, Random Forest, and ElasticNet all perform better with GA-selected subsets than with the full feature set. Specifically, **linear regression** benefits substantially from GA selection. With GA-selected features, it achieves $R^2 = 0.6692$ compared to $R^2 = 0.6316$ when using all 27 features, an improvement of $+0.0376$. Since linear models have no built-in mechanism to ignore irrelevant predictors, they're particularly vulnerable to overfitting when presented with too many features. The GA addresses this by selecting a focused subset. Additionally, **Random Forest** shows the largest improvement. The GA-selected 5 features achieve $R^2 = 0.7060$, while using all features yields only $R^2 = 0.6476$, a gain of $+0.0584$. This result is somewhat surprising given that Random Forest performs implicit feature selection through its tree-splitting mechanism. However, the data suggests that even ensemble methods can suffer when presented with too many predictors. Providing a curated subset allows Random Forest to focus its splits on truly informative variables. Finally, **ElasticNet** also improves with GA selection, going from $R^2 = 0.6400$ (all features) to $R^2 = 0.6753$ (7 features), a gain of $+0.0354$. While ElasticNet's L1 and L2 penalties perform coefficient shrinkage, this operates differently from hard feature selection. The combination of both regularization approaches yields better performance than either alone.

Looking across all three methods, **Random Forest benefits most from GA selection (+0.0584), followed by linear regression (+0.0376), then ElasticNet (+0.0354)**. Thus, note while models without built-in regularization (linear regression) need GA the most, even sophisticated methods like Random Forest still gain a lot. Therefore, the key takeaway is, rather than assuming the model will sort out the right predictors on its own, our baseball example shows that an explicit search (here, a genetic algorithm) can yield a model with stronger cross-validated performance.

## Overall Conclusion

Our analysis reveals several key findings about genetic algorithm-based feature selection. Looking at the baseball salary data across all our tests, GA-based feature selection worked well with every modeling approach we tried. Linear regression, Random Forest, and ElasticNet all performed better when the GA picked a subset of features instead of using everything. The improvements in cross-validated $R^2$ ranged from $+0.0354$ to $+0.0584$, with Random Forest showing the biggest jump. What's interesting here is that Random Forest already does feature selection when it builds trees, but feeding it a cleaner starting set of variables still helped. This tells us that even smart algorithms can get tripped up by too many options.

The penalty parameter gives you a clear way to balance simplicity against accuracy. When we set $\lambda = 0.01$, we got the strongest predictions using 9 features ($R^2 = 0.6753$). Then, bumping it up to $\lambda = 0.05$ cut that down to 6 features with just a small decrease in $R^2$. Thus, which one you pick depends on what you care about more: having the absolute best predictions or keeping the model easy to explain. 

Also, running the same setup five times on linear regression gave us nearly identical results each time. The $R^2$ values barely moved (std = 0.0017) and feature counts stayed between 6 and 7. So even though there's randomness in how the algorithm works, you don't need to run it multiple times and average things out.

Overall, here's what we think is going on. The GA does something different from what methods like ElasticNet or Random Forest do on their own. ElasticNet shrinks coefficients. Random Forest picks variables when splitting trees. But the GA makes a hard call upfront about which features even get considered. That first cut, deciding what goes into the model in the first place, seems to help prevent overfitting across the board. So if you're building models, it's worth running feature selection like this even if you're using a method that's supposed to handle lots of variables. The combination works better than either approach alone.

## Testing 

Our package includes a comprehensive test suite with 30 tests covering unit, integration, and real-world validation scenarios. All tests use pytest and can be run with a single command.

### Running Tests

```python
# Run all tests
cd GA/tests
pytest -v

# Run specific test file
pytest test_unit.py -v
pytest test_integration.py -v
pytest test_real_data.py -v
```

Although pytest will run tests in file-name order by default, the recommended execution order is:
1. Unit tests (test_unit.py).
2. Integration tests (test_integration.py) 
3. Real-data tests (test_real_data.py)

```python
pytest test_unit.py test_integration.py test_real_data.py -v
```

### Test Structure
- `test_unit.py`: Unit tests for individual functions (e.g., fitness calculation, selection); 13 tests
- `test_integration.py`: Integration tests for end-to-end GA runs on synthetic data; 8 tests
- `test_real_data.py`: Tests using real datasets (e.g., baseball salary data); 9 tests

Unit tests run quickly and are our fast "sanity checks". They catch bugs in individual functions before they affect overall performance. Unit tests use fewer CV folds (typically 3-5) for speed. The default `n_folds=10` in `select()` is used for real-data testing and demos in order to match the project's specification for consistency. Integration tests ensure that all components work together correctly on synthetic datasets. Real data tests validate performance on actual datasets, ensuring the package meets the project instructions. These final tests involve the Random Forest and ElasticNet methods, so they run slightly slower. Please note that the parameters for the Random Forest method have been adjusted (reduced n_estimators, max_depth, and min_samples_split) to improve test speed. The demo files use other parameters more suitable for real-world use. 

## Team Contributions 

This project was completed collaboratively by Madison MacDonald, Sonya Kiskachi, and Sharazad Ali. 

### Primary Individual Contributions

**Maddie MacDonald:**
- Designed core GA algorithm including main select and helper functions (baseline linear regression)
- Constructed the implementation of GA to linear regression (demos 1-4)
- Developed vectorized mutation and initalization
- Updated docstrings and comments to all functions in GA.py

**Sonya Kiskachi**
- Implemented the ElasticNet method
- Developed and maintained all testing code, including unit, integration, and real-data tests
- Tuned hyperparameters for both Random Forest and ElasticNet methods to optimize performance
- Created demo scripts for Random Forest and ElasticNet (demos 5-6)

**Sharazad Ismail Ali**
- Implemented Random Forest Method
- Designed and implemented parameter optimization strategies, resulting in more efficicient runtime
- Developed overfitting tests for Random Forest and Elastic Net methods 
- Created demo script for comparing GA-selected features vs using all features (demo 7)
  
**Collaborative Work (all members):** 
- Algorithm design and structure planning
- Thorough code review and testing 
- Results interpretation and documentation, including detailed README
  
## License
This project is licensed under the BSD 3-Clause License.

© 2025 Sonya Kiskachi (1680516).

For full license details, see the [LICENSE](LICENSE) file. 

## References and Resources

* **GA Framework and Testing Approach:**

  * Givens, G. H., & Hoeting, J. A. (2013). *Computational Statistics* (2nd ed.). Wiley. Chapter 3, Section 3.4: Genetic Algorithms, pp. 75-85.

    * Describes the baseball dataset example, GA methodology, and cross-validation for variable selection.

* **Cross-Validation Methodology:**

  * Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning: Data Mining, Inference, and Prediction* (2nd ed.). Springer. Chapter 7: Model Assessment and Selection.

    * Covers k-fold cross-validation, model assessment, and R² calculation.

* **Python Pathlib (File Path Handling):**

  * Python Software Foundation. (2025). *pathlib — Object-oriented filesystem paths.* Python 3 Documentation. [https://docs.python.org/3/library/pathlib.html](https://docs.python.org/3/library/pathlib.html)

    * Discusses cross-platform file path operations and file existence checking.

* **Statistical Testing and Consistency Analysis:**

  * Eiben, A. E., & Smith, J. E. (2015). *Introduction to Evolutionary Computing* (2nd ed.). Springer. Chapter 2: What is an Evolutionary Algorithm?

    * Explains the stochastic nature of evolutionary algorithms, the need for multiple runs, interpreting variance in results, and consistency testing.

## Acknowledgements 
- Professor Chris Paciorek for project guidance and feedback
- Givens & Hoeting's *Computational Statistics* textbook for algorithmic foundation
- UC Berkeley Statistics Department

AI assistance (Clause by Anthropic) was used for code structure and organization suggestions, debugging assistance, and understanding cross-platform file path handling. All core algorithmic decisions and implementation were made by the project team following the general methodologies described in Computational Statistics. 
