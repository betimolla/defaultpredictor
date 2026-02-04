import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

# ==========================================
# MODULE 1: THE SPLITTING ENGINE
# ==========================================

def calculate_gini(y):
    """Calculates Gini Impurity: 1 - sum(p_i^2)"""
    if len(y) == 0: return 0
    counts = np.bincount(y)
    probs = counts / len(y)
    return 1 - np.sum(probs**2)

def find_best_split(X, y, n_features):
    """Finds the optimal feature and threshold to split data."""
    best_gini = float('inf')
    split = {'feat': None, 'thresh': None}
    
    # Feature Subsampling: Select random features to consider for this split
    feat_indices = np.random.choice(X.shape[1], n_features, replace=False)
    
    for feat_idx in feat_indices:
        column = X[:, feat_idx]
        # Test unique values as potential thresholds
        thresholds = np.unique(column)
        
        # Optimization: if many unique values, test percentiles to speed up
        if len(thresholds) > 10:
            thresholds = np.percentile(column, [25, 50, 75])

        for t in thresholds:
            left_mask = column <= t
            y_l, y_r = y[left_mask], y[~left_mask]
            
            if len(y_l) == 0 or len(y_r) == 0: continue
            
            # Weighted Gini Impurity
            w_gini = (len(y_l)/len(y)) * calculate_gini(y_l) + (len(y_r)/len(y)) * calculate_gini(y_r)
            
            if w_gini < best_gini:
                best_gini = w_gini
                split = {'feat': feat_idx, 'thresh': t}
    return split

# ==========================================
# MODULE 2: THE FOREST ARCHITECTURE
# ==========================================

class DecisionTree:
    """A single decision tree grown recursively."""
    def __init__(self, max_depth=5, n_features=None):
        self.max_depth = max_depth
        self.n_features = n_features
        self.tree = None

    def fit(self, X, y, depth=0):
        # Base case: Pure node or max depth reached
        if len(set(y)) == 1 or depth >= self.max_depth or len(y) < 2:
            return np.bincount(y).argmax()
        
        res = find_best_split(X, y, self.n_features)
        if res['feat'] is None:
            return np.bincount(y).argmax()
        
        idx_l = X[:, res['feat']] <= res['thresh']
        left = self.fit(X[idx_l], y[idx_l], depth + 1)
        right = self.fit(X[~idx_l], y[~idx_l], depth + 1)
        
        return {'feat': res['feat'], 'thresh': res['thresh'], 'l': left, 'r': right}

    def predict_row(self, x, node):
        if not isinstance(node, dict): return node
        if x[node['feat']] <= node['thresh']:
            return self.predict_row(x, node['l'])
        return self.predict_row(x, node['r'])
class IndustrialForest:
    """Random Forest implementing Bootstrap and Feature Subsampling."""
    def __init__(self, n_trees=10, max_depth=5):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.trees = []
        self.oob_indices = [] # Stores which indices were NOT used for each tree

    def fit(self, X, y):
        n_samples, n_feats = X.shape
        n_sub_feats = int(np.sqrt(n_feats))
        
        for _ in range(self.n_trees):
            # Bootstrap Sampling
            indices = np.random.choice(n_samples, n_samples, replace=True)
            oob_idx = np.setdiff1d(np.arange(n_samples), indices)
            
            tree = DecisionTree(max_depth=self.max_depth, n_features=n_sub_feats)
            tree.tree = tree.fit(X[indices], y[indices])
            
            self.trees.append(tree)
            self.oob_indices.append(oob_idx)

    def predict(self, X):
        # Aggregate predictions from all trees
        all_preds = np.array([[t.predict_row(x, t.tree) for t in self.trees] for x in X])
        # Majority vote
        return np.array([np.bincount(row).argmax() for row in all_preds])

# ==========================================
# MODULE 3: EVALUATION (OOB vs TEST ERROR)
# ==========================================

# 1. Generate Synthetic Data (Simulating the UCI Credit Dataset)
X, y = make_classification(n_samples=1000, n_features=20, n_informative=15, random_state=42)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

oob_errors = []
test_errors = []
tree_counts = [1, 5, 10, 20, 50, 100]

print("Training Forest and calculating errors...")

for n in tree_counts:
    rf = IndustrialForest(n_trees=n, max_depth=5)
    rf.fit(X_train, y_train)
    
    # Test Set Error
    test_preds = rf.predict(X_test)
    test_err = 1 - np.mean(test_preds == y_test)
    test_errors.append(test_err)
    
    # OOB Error Calculation
    # For each sample, predict using only trees where that sample was Out-of-Bag
    oob_preds = []
    for i in range(len(X_train)):
        votes = []
        for t_idx, tree in enumerate(rf.trees):
            if i in rf.oob_indices[t_idx]:
                votes.append(tree.predict_row(X_train[i], tree.tree))
        if votes:
            oob_preds.append(np.bincount(votes).argmax() != y_train[i])
            
    oob_err = np.mean(oob_preds) if oob_preds else 1.0
    oob_errors.append(oob_err)
    print(f"Trees: {n} | Test Error: {test_err:.4f} | OOB Error: {oob_err:.4f}")

# Plotting Results
plt.figure(figsize=(10, 6))
plt.plot(tree_counts, test_errors, label='Test Set Error', marker='o')
plt.plot(tree_counts, oob_errors, label='OOB Error', marker='s')
plt.xlabel('Number of Trees')
plt.ylabel('Error Rate')
plt.title('Industrial Forest Performance: OOB vs Test Error')
plt.legend()
plt.grid(True)
plt.show()