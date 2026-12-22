"""Population stability index next to model importance."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier

SEED = 107


def psi(expected, actual, bins=10):
    edges = np.quantile(expected, np.linspace(0, 1, bins + 1))[1:-1]
    e = np.bincount(np.searchsorted(edges, expected), minlength=bins) / len(expected)
    a = np.bincount(np.searchsorted(edges, actual), minlength=bins) / len(actual)
    e, a = np.clip(e, 1e-4, None), np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def run():
    X, y = make_classification(8000, n_features=6, n_informative=3, n_redundant=0,
                               shuffle=False, random_state=SEED)
    order = np.random.default_rng(SEED).permutation(len(y))
    X, y = X[order], y[order]
    model = RandomForestClassifier(150, random_state=SEED).fit(X[:4000], y[:4000])
    base = model.score(X[4000:], y[4000:])
    rows = []
    for j in range(6):
        live = X[4000:].copy()
        live[:, j] += X[:, j].std()  # shift one feature by one sd
        rows.append({"feature": f"f{j}", "psi": psi(X[:4000, j], live[:, j]),
                     "importance": model.feature_importances_[j],
                     "accuracy_lost": base - model.score(live, y[4000:])})
    table = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(table.importance, table.accuracy_lost, s=200 * table.psi, color="#d9531e", alpha=0.7)
    for _, r in table.iterrows():
        ax.annotate(r.feature, (r.importance, r.accuracy_lost))
    ax.set_xlabel("importance")
    ax.set_ylabel("accuracy lost when this feature drifts")
    return table, fig


if __name__ == "__main__":
    from report import save

    save(*run())
