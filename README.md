# Watching for data drift

**Question:** Which features drifted, and does the drift matter to the model?

## Result

![result](figure.png)

| feature | psi | importance | accuracy_lost |
|---|---|---|---|
| f0 | 1.155 | 0.1935 | 0.103 |
| f1 | 1.0937 | 0.5434 | 0.2672 |
| f2 | 0.9053 | 0.1485 | 0.1587 |
| f3 | 0.9426 | 0.0399 | 0.0028 |
| f4 | 0.9151 | 0.0364 | 0.0005 |
| f5 | 0.9895 | 0.0384 | 0.0002 |

Every feature drifted by a similar PSI, but only shifts in the features the model relies on cost much accuracy.

## Run it

```bash
pip install -r requirements.txt
python -m unittest -v
python experiment.py
```

`notebook.ipynb` is the same thing as a self-contained Kaggle notebook. No downloads needed.

## Keep in mind

Drift is simulated. PSI thresholds are rules of thumb.

This is a small teaching study. The numbers describe this setup only, and an explanation of a
model is not evidence that a feature causes anything.
