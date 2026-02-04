

**Industrial Loan Default Predictor (Random Forest)**

**Project Description**
- Purpose: Predict whether a borrower will default on a loan (`1`) or not (`0`).
- Approach: A Random Forest–style ensemble implemented in pure Python with NumPy. The implementation is educational and demonstrates decision tree construction, Gini impurity splitting, bootstrap sampling, and out-of-bag (OOB) evaluation.

**Key Features**
- Recursive decision tree growth with configurable maximum depth and minimum node size.
- Splitting using Gini impurity to select informative thresholds.
- Ensemble creation via bootstrap sampling and feature subsampling (approximately $\sqrt{n\_features}$ features considered per split).
- Built-in OOB evaluation to estimate generalization without a separate validation set.

**Requirements**
- Python 3.8 or later (recommended).
- NumPy.
- Matplotlib (optional — for plotting results).
- scikit-learn (optional — for dataset helpers or baseline comparisons).

Install the required packages with:

```powershell
pip install numpy matplotlib scikit-learn
```

**How to Run**
- If your workspace folder contains spaces, wrap the path in quotes in PowerShell:

```powershell
cd "Default Predictor"
python loan.py
```

**Understanding the Output**
- The script typically reports or plots two error curves:
	- Test set error (error on unseen data).
	- OOB error (error estimated from out-of-bag samples).
- Often both curves flatten after a certain number of trees (commonly 50–100), indicating diminishing returns from adding more trees.

**File / Function Overview**
- `calculate_gini(y)`: Compute the Gini impurity for labels `y`.
- `find_best_split(X, y)`: Search for the best feature and threshold to split a node.
- `DecisionTree`: Class implementing a single decision tree.
- `IndustrialForest` (or similarly named): Class that manages the ensemble and aggregates predictions.

**Next Steps (optional)**
- Add a minimal example dataset and a short usage example.
- Improve inline documentation and function docstrings in `loan.py`.
- Add command-line options to configure the number of trees, maximum depth, and other hyperparameters.
