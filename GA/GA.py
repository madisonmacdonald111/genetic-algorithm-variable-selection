import numpy as np
from sklearn.linear_model import ElasticNet
from sklearn.ensemble import RandomForestRegressor  

def _fit_and_predict(X_train, y_train, X_test, method, method_params=None):
    """
    Fit a predictive model based on `method` specified and return predictions.
    This function allows the GA to work with different types of models seamlessly
    Methods:
        - "lm": linear regression (original behavior)
        - "rf": random forest regression
        - "elasticnet": elastic net regression

    Parameters 
    ----------
    X_train : numpy.ndarray 
        Training predictor matrix, shape (n_train_samples, n_features)
    y_train : numpy.ndarray
        Training response vector, shape (n_train_samples,)
    X_test : numpy.ndarry
        Test predictor matrix, shape (n_test_samples, n_features)
    method : str 
        Prediction method to use: 
        - "lm": Linear Regression (simple linear model) 
        - "rf": Random Forest regression 
        - "elasticnet": ElasticNet regression (L1 + L2 regularization)
    method_params : dict or None, optional
        Custom hyperparameters for the chosen model. If None, uses defaults.
        Examples: {"n_estimators": 100} for RF, {"alpha": 0.1} for ElasticNet

    Returns
    -------
    numpy.ndarray
        Predictions for X_test, shape (n_test_samples,)
        Returns array of NaN values if linear regression fails (singular matrix)
    """
    
    # Ensure method_params is a dictionary (even if user passes None)
    if method_params is None:
        method_params = {}

    # METHOD 1: Linear Regression (OLS) 
    if method == "lm":
        # Add intercept column (column of 1s) to both train and test sets 
        X_train_i = np.column_stack([np.ones(len(X_train)), X_train])
        X_test_i = np.column_stack([np.ones(len(X_test)), X_test])

        try:
            # Solve the linear system: X.train @ coefficients = y_train
            # Uses least squares: minimizes sum of square residuals 
            # rcond=None uses machine precision for rank determination 
            coef = np.linalg.lstsq(X_train_i, y_train, rcond=None)[0]    # VECTORIZED

            # Generate predictions using fitted coefficients 
            preds = X_test_i @ coef    # VECTORIZED
        except np.linalg.LinAlgError:
            # If matrix is singular (columns are linearly dependent), return NaN to signal failure to the calling function
            return np.full(len(X_test), np.nan)

        return preds
    
    # METHOD 2: Random Forest Regression 
    elif method == "rf":
        # Set up default hyperparameters for Random Forest 
        # These are tuned for the baseball dataset but can be overridden 
        default_params = dict(
            n_estimators=10,    # Number of trees in the forest (lower = faster) 
            max_depth=5,    # Maximum depth of each tree (prevents overfitting in small datasets)
            min_samples_split=20,    # Minimum samples required to split a node 
            random_state=243,    # Seed for reproducibility 
            n_jobs=-1    # Use all available CPU cores for parallel training 
        )

        # Override defaults with any user-provided parameters 
        # Example: if user passes {"n_estimators": 100}, that replaces the default 10 
        default_params.update(method_params) 

        # Create and train the Random Forest model 
        model = RandomForestRegressor(**default_params)  
        model.fit(X_train, y_train)    # Fit model on training data 
        return model.predict(X_test)

    # METHOD 3: ElasticNet Regression (L1 + L2 Regularization)
    elif method == "elasticnet":
        # Set up default hyperparameters for ElasticNet 
        # ElasticNet combines Ridge (L2) and Lasso (L1) penalties 
        default_params = dict(
            alpha=0.01,    # Overall regularization strength (lower = less penalty)
            l1_ratio=0.5,    # Balance between L1 and L2 (0.5 = equal mix)
            random_state=243,    # Seed for reproducibility 
            max_iter=10000    # Maximum iterations for convergence
        )

        # Override defaults with any user-provided parameters
        default_params.update(method_params)  

        # Create and train the ElasticNet model 
        model = ElasticNet(**default_params)  
        model.fit(X_train, y_train)    # Fit model on training data
        return model.predict(X_test)

    # If user provides and invalid method name, raise an error with helpful message 
    else:
        raise ValueError(f"Unknown method '{method}'")

def _calculate_r2_cv(X, y, chromosome, n_folds, method, method_params=None):
    """
    Calculate cross-validated R^2 for a given feature subset. 

    This function evaluates how well a specific set of features predicts the response using k-fold cross-validation. 
    Supports linear regression, random forest, and elastic net.

    Parameters 
    ----------
    X : numpy.ndarray 
        Full predictor matrix, shape (n_samples, n_features)
    y : numpy.ndarray
        Response vector, shape (n_samples,)
    chromosome : numpy.ndarry
        Binary array indicating which features to use (1 = include, 0 = exclude)
        Shape: (n_features,)
    n_folds : int 
        Number of cross-validation folds (e.g., 10 - default in select)
    method : str
        Prediction method: "lm", "rf", or "elasticnet"
    method_params : dict or None, optional 
        Custom hyperparameters for the prediction method

    Returns
    -------
    float 
        Cross-validated R^2 score (1 = perfect, 0 = no better than mean, negative = worse than mean) 
        Returns -1e10 if no features selected or if model fitting fails 
    """

    # --- Step 1: Extract selected features ---

    # Convert binary chromosome to boolean mask (True where gene = 1)
    selected = chromosome == 1

    # If no features are selected, return very low R^2 to penalize this solution 
    # This prevents the GA from selecting empty feature sets 
    if not np.any(selected):
        return -1e10

    # Extract only the selected columns from predictor matrix 
    Xs = X[:, selected]

    # Get total number of samples for fold size calculations 
    n = len(y)

    # --- Step 2: Prepare Cross-validation Folds ---

    # Create array of sample indices
    indices = np.arange(n)

    # Randomly shuffle indices to ensure folds are randomized 
    # This prevents any ordering bias in the original data 
    np.random.shuffle(indices)

    # Calculate how many samples go in each fold 
    fold_size = n // n_folds

    # Initialize array to store predictions for ALL samples 
    preds = np.zeros(n)

    # --- Step 3 - Perform K-Fold Cross-Validation ---

    # Loop through each fold (e.g., fold 0, 1, 2, ..., 9 for 10-fold CV)
    for fold in range(n_folds):

        # --- Define Test Set for This Fold --- 

        # Calculate starting index for test set 
        # Fold 0: test_start = 0, Fold 1: test_start = fold_size, etc.
        test_start = fold * fold_size

        # Calculate the ending index for test set 
        # For last fold, use all remaining samples to handle when n % n_folds != 0
        # Example: if n=103 and n_folds=10, last fold gets 13 samples instead of 10
        test_end = test_start + fold_size if fold < n_folds - 1 else n

        # Get indices of sample in the test set for this fold 
        test_idx = indices[test_start:test_end]

        # --- Define Training Set for This Fold ---

        # Training set = everything EXCEPT the test set 
        # Concatenate indices before test_start with indices after test_end
        train_idx = np.concatenate([indices[:test_start], indices[test_end:]])

        # --- Split Data into Train and Test ---
        
        # Extract training features and response for this fold 
        X_train, y_train = Xs[train_idx], y[train_idx]

        # Extract test features for this fold 
        X_test = Xs[test_idx]

        # --- Fit Model and Make Predictions ---

        # Train model on this fold's training data and predict on test data 
        # This is where the actual model fitting happens (LM, RF, or ElasticNet)
        fold_preds = _fit_and_predict(X_train, y_train, X_test, method, method_params)

        # --- Check for Model Failure --- 

        # If model fitting failed (e.g., singular matrix in linear regression)
        # _fit_and_predict returns NaN values. Detect this and return very low R^2
        if np.any(np.isnan(fold_preds)):
            return -1e10

        # --- Store predictions ---
        preds[test_idx] = fold_preds

    # --- Step 4: Calculate Cross-Validated R^2 ---

    # Calculate residual sum of squares 
    ss_res = np.sum((y - preds)**2)    # VECTORIZED

    # Calculate the total sum of squares 
    ss_tot = np.sum((y - np.mean(y))**2)    # VECTORIZED

    # Calculate R^2 using the standard formula 
    # R^2 = 1 - (SS_residual/SS_total)
    return 1 - ss_res/ss_tot

def _calculate_r2_cv_all_features(X, y, method, n_folds=10, method_params=None):
    """
    Calculate baseline cross-validated R^2 using ALL available features (no feature selection).

    This function provides a baseline for comparison: 
    It shows how well the model performs when using every predictor without any feature selection. 
    
    This is useful for evaluating whether the GA's feature selection actually improves performance or is redundant.

    Parameters
    ----------
    X : numpy.ndarray
        Full predictor matrix, shape (n_samples, n_features)
    y : numpy.ndarray
        Response vector, shape (n_samples,)
    method : str
        Prediction method: "lm", "rf", or "elasticnet"
    n_folds : int, optional
        Number of cross-validation folds. Default is 10.
    method_params : dict or None, optional
        Custom hyperparameters for the prediction method

    Returns 
    -------
    float 
        Cross-validated R^2 when using all features (no selection)

    Notes
    -----
    This is primarily a testing utility. It's used in experiments to answer: 
    "Does the GA help, or would we be better off just using all the features?"
    
    For models with built-in regularization (RF, ElasticNet), using all features
    might actually outperform the GA's subset selection.
    """

    # Get the toal number of features in the dataset 
    n_features = X.shape[1]
    
    # Create a chromosome where every gene is 1 (include all features)
    # This is the opposite of feature selection - it's "feature inclusion"
    chromosome = np.ones(n_features, dtype=int)

    # Rather than duplicating the cross-validation logic, we cleverly reuse existing CV function
    # This ensures consistency: same CV splits, same fitting procedure, same R² calculation
    return _calculate_r2_cv(X, y, chromosome, n_folds, method, method_params)

def _calculate_fitness(X, y, chromosome, penalty, n_folds, method, method_params=None):
    """
    Calculate the fitness score for a chromosome (feature subset).
    Fitness determines how "good" a particular feature subset is.
    In genetic algorithms, higher fitness = better solution = more likely to be selected for breeding.

    The fitness balances two competing goals: 
    1. High predictive performance (high R^2)
    2. Model simplicity (fewer features)

    Formula: Fitness = R^2_cv - lambda × (fraction of features selected)

    Parameters 
    ----------
    X : numpy.ndarray
        Full predictor matrix, shape (n_samples, n_features)
    y : numpy.ndarray
        Response vector, shape (n_samples,)
    chromosome : numpy.ndarray
        Binary array indicating which features to use (1 = include, 0 = exclude)
        Shape: (n_features,)
    penalty : float
        Sparsity penalty parameter (lambda). Higher values encourage fewer features.
    n_folds : int
        Number of cross-validation folds for R² calculation
    method : str
        Prediction method: "lm", "rf", or "elasticnet"
    method_params : dict or None, optional
        Custom hyperparameters for the prediction method

    Returns
    -------
    float
        Fitness score (higher = better)
        Returns -1e10 for invalid chromosomes (no features selected)
    """

    # Validate chromosome: check if chromosome selected zero features (all genes are 0)
    # This is invalid: you can't fit a model with no predictors
    # Return extremely low fitness to ensure this chromosome is never selected
    if chromosome.sum() == 0:
        return -1e10

    # Calculate predictive performance (R^2) 
    # Evaluate how well this feature subset predicts the response
    r2 = _calculate_r2_cv(X, y, chromosome, n_folds, method, method_params)

    # Calculate what fraction of available features this chromosome selected
    # This measures model complexity (more features = more complex)
    fraction_selected = chromosome.sum() / len(chromosome)

    # Apply the fitness formula: R² - λ × fraction_selected
    # This creates a tradeoff:
    # - Adding useful features increases R² (good) but increases penalty (bad)
    # - Removing features decreases R² (bad) but decreases penalty (good)
    # The GA will evolve toward the sweet spot: best R^2 with fewest features 
    return r2 - penalty * fraction_selected

def _rank_population(fitness_scores):
    """
    Convert raw fitness scores to ranks to prevent premature convergence.
    
    Rank-based selection is more robust than fitness-proportional selection because
    it prevents a few "super-fit" individuals from dominating the breeding process
    early in evolution.
    
    This maintains population diversity and prevents the GA from
    getting stuck in local optima.

    Parameters
    ----------
    fitness_scores : numpy.ndarray
        Raw fitness values for all individuals in the population
        Shape: (pop_size,)

    Returns
    -------
    numpy.ndarray
        Ranks for each individual (1 = worst, pop_size = best)
        Shape: (pop_size,)

    Notes
    -----
    Why ranks instead of raw fitness?
    - If one individual has fitness 0.95 and others have 0.60-0.65, the first
      individual would dominate breeding if we used fitness directly
    - With ranks, the best individual gets rank 20 (in pop of 20), second-best
      gets 19, etc. This creates more balanced selection pressure.

    Examples
    --------
    fitness_scores = [0.50, 0.80, 0.60, 0.90]
    ranks = [1, 3, 2, 4]  # 0.50 is worst (rank 1), 0.90 is best (rank 4)
    """

    # Step 1: np.argsort(fitness_scores)
    # - Returns indices that would sort the array

    # Step 2: np.argsort(result_from_step_1)
    # - Sorts the indices from step 1, giving position of each element
    # - This gives us the rank (0-indexed)

    # Step 3: Add 1 to convert from 0-indexed to 1-indexed ranks
    # - Makes ranks intuitive: 1 = worst, 2 = second-worst, ..., n = best
    
    # Result: fitness_scores[i] with rank[i] means it's the rank[i]-th best
    return np.argsort(np.argsort(fitness_scores)) + 1


def _tournament_selection(ranks, tsize=3):
    """
    Select one parent for breeding using tournament selection.

    Tournament selection is a popular parent selection method in GAs. It works by:
    1. Randomly choosing a small group of individuals (the "tournament")
    2. Selecting the best individual from that group as the parent

    This provides good selection pressure while maintaining diversity.
    Individuals with higher ranks are more likely to be selected. 
    But, even low-ranked individuals have a chance if they happen to be in a tournament with other low-ranked individuals.

    Parameters
    ----------
    ranks : numpy.ndarray
        Rank values for all individuals (1 = worst, pop_size = best)
        Shape: (pop_size,)
    tsize : int, optional 
        Tournament size (number of individuals competing). Default is 3.
        - Larger tournaments → stronger selection pressure (best individuals dominate)
        - Smaller tournaments → weaker selection pressure (more diversity)

    Returns
    -------
    int 
        Index of the selected parent from the population 

    Examples
    --------
    Population of 20 individuals, ranks = [1, 2, 3, ..., 20]
    Tournament of size 3 randomly picks indices [5, 12, 8]
    Their ranks are [6, 13, 9]
    Winner: index 12 (highest rank = 13)
    Return: 12
    """

    # --- Step 1: Randomly select tournament participants ---
    # Randomly choose 'tsize' individuals from the population to compete 
    # replace=False ensures we don't pick the same individual twice
    idx = np.random.choice(len(ranks), tsize, replace=False)

    # --- Step 2: Determine Tournament Winner --- 
    # Among the selected individuals, find the one with the HIGHEST rank
    # ranks[idx] gets the ranks of tournament participants
    # np.argmax finds position of maximum rank within the tournament
    # idx[...] converts that position back to the original population index
    return idx[np.argmax(ranks[idx])]


def _crossover(parent1, parent2):
    """
    Perform single-point crossover to create two offspring from two parents. 

    Crossover is the primary mechanism for combining genetic material in a GA.
    It allows good features (genes) from both parents to be inherited by offspring,
    potentially creating solutions that are better than either parent.

    Single-point crossover works like this:
    1. Choose a random split point in the chromosome
    2. Take genes before the split from parent1, genes after from parent2 -> offspring1
    3. Take genes before the split from parent2, genes after from parent1 -> offspring2

    Parameters 
    ----------
    parent1 : numpy.ndarray
        First parent chromosome (binary array of feature selections)
        Shape: (n_features,)
    parent2 : numpy.ndarray
        Second parent chromosome (binary array of feature selections)
        Shape: (n_features,)

    Returns
    -------
    tuple of numpy.ndarray 
        Two offspring chromosomes created by swapping genetic material
        (offspring1, offspring2), each with shape (n_features,)
    """

    # Determine chromosome length - get number of genes (features) in the chromosome 
    # Both parents should have the same length 
    n_genes = len(parent1)
    
    # Handle edge case: single gene chromosome 
    # If there's only one gene, crossover can't happen (no split point exists) 
    # Just return copies of the parents as offspring
    # This prevents np.random.randint(1, 1) which would cause an error
    if n_genes == 1:
        return parent1.copy(), parent2.copy()

    # Choose random crossover point - select random position to split the chromosome
    point = np.random.randint(1, n_genes)

    # Create offspring by swapping genetic segments
    # Offspring 1: Take left segment from parent1, right segment from parent2
    # Offspring 2: Take left segment from parent2, right segment from parent1
    # np.concatenate joins them together
    return (
        np.concatenate([parent1[:point], parent2[point:]]),
        np.concatenate([parent2[:point], parent1[point:]])
    )


def _mutate(chromosome, mutation_rate):
    """
    Randomly flip genes (0->1 or 1->0) with probability = mutation_rate to introduce genetic diversity.

    Mutation is essential in genetic algorithms because it:
    1. Explores new regions of solution space that crossover alone can't reach
    2. Prevents premature convergence to local optima
    3. Maintains population diversity over many generations

    Without mutation, the GA could only recombine existing genes. 
    If the initial population doesn't contain a particular good feature combination, 
    crossover alone would never discover it. 

    Parameters
    ----------
    chromosome : numpy.ndarray
        Binary chromosome to mutate (will be modified in-place)
        Shape: (n_features,)
    mutation_rate : float
        Probability that each gene will flip (typically 0.01 = 1%)
        - Lower rate (0.001): Conservative, slow exploration
        - Typical rate (0.01): Good balance
        - Higher rate (0.05): Aggressive, may disrupt good solutions

    Returns
    -------
    numpy.ndarray
        Mutated chromosome (same as input, modified in-place)

    Notes
    -----
    Vectorized implementation: 
    Instead of looping through genes one-by-one (slow), we generate all random 
    numbers at once using NumPy (fast). This is ~10x faster for typical chromosomes. 
    """

    # Get chromosome length - store number of genes for convenience
    n = len(chromosome)

    # VECTORIZED MUTATION: Generate all random numbers at once 
    # Generate n random numbers in [0, 1) all at once (vectorized operation)
    random_values = np.random.random(n)    # VECTORIZED

    # Create boolean mask: True where random value < mutation_rate
    # These positions will be mutated
    mutations = random_values < mutation_rate    # VECTORIZED

    # Apply mutations: flip selected genes 
    # Flip bits at positions where mutations is True
    # Formula: 1 - x flips binary values (0→1, 1→0)
    # This is a vectorized operation: all mutations happen simultaneously
    chromosome[mutations] = 1 - chromosome[mutations]

    # Ensure at least one feature is selected
    # After mutation, it's possible (though rare) that all genes became 0
    # This would mean no features are selected, which is invalid
    # If this happens, randomly select one feature to turn on
    if chromosome.sum() == 0:
        chromosome[np.random.randint(n)] = 1

    # Return mutated chromosome
    # Note: chromosome was modified in-place, but return it for convenience
    return chromosome


# CHANGED: added method_params argument in signature and docstring
def select(
    X,
    y,
    penalty=0,
    method="lm",
    method_params=None,  
    pop_size=20,
    n_gen=100,
    mutation_rate=0.01,
    n_folds=10
):
    """
    Variable selection using a genetic algorithm.

    This is the main public facing function that runs the genetic algorithm to find 
    an optimal subset of features for prediction. It evolves a population of feature subsets over multiple generations,
    using fitness to guide selection toward solutions with good predictive performance and appropriate model complexity.

    Parameters
    ----------
    X : numpy.ndarray
        Predictor matrix of shape (n_samples, n_features)
        Each row is an observation, each column is a potential predictor
    y : numpy.ndarray
        Response vector of shape (n_samples,)
        The outcome variable you want to predict
    penalty : float, optional
        Penalty parameter lambda for sparsity. Default is 0.
        Penalized fitness = R2 - penalty * (fraction of predictors selected)
        - lambda = 0: No penalty, only R^2 matters
        - lambda = 0.05: Moderate penalty (recommended starting point)
        - lambda = 0.1: Strong penalty, very sparse models
    method : str, optional
        Model type for prediction. Default is "lm".
        Options: "lm" (linear regression), "rf" (Random Forest), "elasticnet"
    method_params : dict or None, optional
        Custom hyperparameters for the chosen model. Default is None (use defaults).
        Examples: 
            method="rf", method_params={"n_estimators": 500, "max_depth": 10}
            method="elasticnet", method_params={"alpha": 0.1, "l1_ratio": 0.8}
    pop_size : int, optional
        Number of candidate solutions (chromosomes) per generation. Default is 20.
        Larger populations explore more solutions but run slower.
    n_gen : int, optional
        Number of generations to evolve. Default is 100.
        More generations -> better solutions but longer runtime
    mutation_rate : float, optional
        Probability of flipping each gene during mutation. Default is 0.01 (1%).
        Higher rates increase exploration but may disrupt good solutions.
    n_folds : int, optional
        Number of cross-validation folds for fitness evaluation. Default is 10.

    Returns
    -------
    dict
        Dictionary containing:
        - 'selected' (numpy.ndarray): numpy array of selected feature indices (0-indexed)
        - 'R2' (float): cross-validated R-squared of the selected model
        - 'R2pen' (float): penalized R-squared (R2 - penalty * fraction_selected)
        - 'method' (str): model type used

    Examples
    --------
    Basic usage with default linear regression: 
    >>> result = select(X, y, penalty=0.05)
    >>> print(f"Selected {len(result['selected'])} features")
    >>> print(f"R^2 = {result['R2']:.4f}")

    Using Random Forest with custom hyperparameters:
    >>> result = select(X, y, penalty=0.05, method="rf", method_params={"n_estimators": 200})
    >>> selected_features = result['selected']

    Using ElasticNet with strong L1 penalty:
    >>> result = select(X, y, penalty=0.1, method="elasticnet", method_params={"alpha": 0.5, "l1_ratio": 0.9})
    """
    # --- INPUT VALIDATION: Ensure X and y are NumPy Arrays --- 

    # Check if X is a NumPy array; if not, try to convert from pandas
    if not isinstance(X, np.ndarray):
        # If X has a .values attribute (pandas DataFrame), convert it
        if hasattr(X, 'values'):
            X = X.values
        else:
            # If X is neither NumPy nor pandas, raise an error
            raise TypeError("X must be a numpy array or pandas DataFrame")
    
    # Same validation for y (response vector)
    if not isinstance(y, np.ndarray):
        # If y has a .values attribute (pandas Series), convert it
        if hasattr(y, 'values'):
            y = y.values
        else:
            # If y is neither NumPy nor pandas, raise an error
            raise TypeError("y must be a numpy array or pandas Series")

    # --- INPUT VALIDATION: Check Array Dimensions ---

    # X must be 2-dimensional (rows = samples, columns = features)
    if X.ndim != 2:
        raise ValueError("X must be a 2D array")

    # y must be 1-dimensional (vector of response values)
    if y.ndim != 1:
        raise ValueError("y must be a 1D array")

    # X and y must have the same number of rows (one response per sample)
    if len(X) != len(y):
        raise ValueError("X and y must have the same number of samples")

    # --- INITIALIZATION: Setup for Genetic Algorithm ---

    # Store number of features for creating chromosomes
    # Each chromosome will have n_features genes (one per feature)
    n_features = X.shape[1]

    # --- STEP 1: Initialize Population with Random Chromosomes ---

    # Create initial population: pop_size random binary chromosomes
    # Each chromosome is a binary array: 1 = include feature, 0 = exclude
    population = np.random.randint(0, 2, size=(pop_size, n_features))

    # --- STEP 1.5: Fix Empty Chromosomes (VECTORIZED) ---
    # Some random chromosomes might have all zeros (no features selected)
    # This is invalid, so we need to ensure each chromosome has >= 1 feature

    # Create boolean mask: True for chromosomes with sum = 0 (all genes are 0)
    # population.sum(axis=1) sums across features for each chromosome
    empty_mask = population.sum(axis=1) == 0

    # Count how many empty chromosomes we found
    n_empty = empty_mask.sum()

    # If there are any empty chromosomes, fix them
    if n_empty > 0: 
        # For each empty chromosome, randomly select ONE feature to turn on
        # Generate n_empty random feature indices
        random_features = np.random.randint(0, n_features, size=n_empty)

        # Get the indices of empty chromosomes in the population
        # np.where(empty_mask)[0] finds positions where empty_mask is True
        empty_indices = np.where(empty_mask)[0]

        # Set the randomly chosen feature to 1 for each empty chromosome
        population[empty_indices, random_features] = 1

    # --- STEP 2: Initialize Tracking for Best Solution ---
    # Throughout evolution, we'll track the best chromosome ever found

    # Initialize to None (no best solution yet)
    best_chromosome = None

    # Initialize best fitness to negative infinity
    # Any real fitness score will be better than this
    best_fitness = -np.inf

    # --- STEP 3: MAIN Evolutionary Loop

    # Evolve the population over n_gen generations
    # Each generation: evaluate fitness -> select parents -> create offspring
    for generation in range(n_gen):

        # --- Step 3a: Evaluate Fitness for All Chromosomes ---
        
        # Create array to store fitness score for each individual
        fitness_scores = np.zeros(pop_size)

        # Calculate fitness for each chromosome in the population
        for i in range(pop_size):
            fitness_scores[i] = _calculate_fitness(
                X, y, population[i], penalty, n_folds, method, method_params  # CHANGED
            )

        # --- Step 3b: Track Best Solution So Far ---
        
        # Find the chromosome with highest fitness in current generation
        max_idx = np.argmax(fitness_scores)    # VECTORIZED
        
        # If this generation's best is better than overall best, update it
        if fitness_scores[max_idx] > best_fitness:
            best_fitness = fitness_scores[max_idx]
            # Store a COPY so it doesn't get modified later
            best_chromosome = population[max_idx].copy()

        # --- Step 3c: Selection - Convert Fitness to Ranks ---

        # Convert raw fitness scores to ranks for selection
        # This prevents super-fit individuals from dominating reproduction
        # Higher rank = better fitness = more likely to be selected as parent
        ranks = _rank_population(fitness_scores)

        # --- Step 3d: Create Next Generation via Breeding ---

        # Initialize empty population for next generation
        # Same size and shape as current population
        new_population = np.zeros_like(population)

        # Create offspring in pairs (each crossover produces 2 children)
        # Loop in steps of 2: i = 0, 2, 4, 6, ..., pop_size-2
        for i in range(0, pop_size, 2):

            # --- Parent Selection ---
            # Use tournament selection to choose two parents
            # Higher-ranked individuals are more likely to win tournaments
            p1 = population[_tournament_selection(ranks)]
            p2 = population[_tournament_selection(ranks)]

            # --- Crossover ---
            # Combine genetic material from both parents to create two children
            c1, c2 = _crossover(p1, p2)

            # --- Mutation ---
            # Randomly flip some genes to maintain diversity
            # Store first child in position i
            new_population[i] = _mutate(c1, mutation_rate)

            # Store second child in position i+1 (if there's room)
            # The "if" handles odd population sizes
            if i + 1 < pop_size:
                new_population[i+1] = _mutate(c2, mutation_rate)

        # --- Step 3e: Replace Old Population with New Generation ---

        # The new generation becomes the current population for next iteration
        # The old generation is discarded (only the best_chromosome is preserved)
        population = new_population

    # --- STEP 4: Prepare Final Results ---
    # After all generations complete, extract information about best solution

    # Get indices of selected features (where chromosome has 1s)
    # np.where returns a tuple, [0] gets the array of indices
    selected = np.where(best_chromosome == 1)[0]
    
    # Recalculate R^2 for the best chromosome to get final accurate score
    # (fitness was calculated many generations ago, re-evaluate for precision)
    r2 = _calculate_r2_cv(X, y, best_chromosome, n_folds, method, method_params)

    # Calculate fraction of features selected for penalty calculation
    fraction_selected = best_chromosome.sum() / n_features

    # Calculate penalized R^2 (same formula used in fitness)
    r2_pen = r2 - penalty * fraction_selected

    # --- STEP 5: Return Results as Dictionary ---
    return {
        "selected": selected,    # Array of selected feature indices
        "R2": r2,    # Cross-validated R-squared
        "R2pen": r2_pen,    # Penalized R-squared
        "method": method    # Model type used
    }
