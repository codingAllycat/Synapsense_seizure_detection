# Setup cells for notebooks 01-04

Paste the cell for that notebook at the very top and run it once. `%pip` installs into the kernel the notebook is using (your `.venv`), so it lands in the right Python. Already-installed packages are skipped, so running it again is harmless.

After the first install, **restart the kernel** (VS Code: "Restart" at the top of the notebook), then run the notebook from the top.

All four notebooks use the same packages, so `requirements.txt` (in the same folder) lists them once. Instead of the per-notebook cells, you can run `pip install -r requirements.txt` in the terminal with the `.venv` active.

| Notebook | Needs |
|---|---|
| 01_preprocessing | numpy, pandas, scipy, matplotlib |
| 02_split_features | numpy, pandas, scipy, scikit-learn, matplotlib |
| 03_osd_baseline | numpy, pandas, scipy |
| 04_train_evaluate | numpy, pandas, matplotlib, scikit-learn, joblib |

## 01_preprocessing

```python
# Setup (run once, then restart the kernel)
%pip install numpy pandas scipy matplotlib
```

## 02_split_features

```python
# Setup (run once, then restart the kernel)
%pip install numpy pandas scipy scikit-learn matplotlib
```

## 03_osd_baseline

```python
# Setup (run once, then restart the kernel)
%pip install numpy pandas scipy
```

## 04_train_evaluate

```python
# Setup (run once, then restart the kernel)
%pip install numpy pandas matplotlib scikit-learn joblib
```

## Optional check (any notebook, after the restart)

Prints the versions and checks that the data folder is where the notebooks expect it (`../data` seen from the notebook).

```python
# Check: package versions and the data folder
import sys
from pathlib import Path
import numpy, pandas, scipy, sklearn, matplotlib, joblib
print('python', sys.version.split()[0])
for m in [numpy, pandas, scipy, sklearn, matplotlib, joblib]:
    print(f'{m.__name__:12s} {m.__version__}')
ROOT = Path('..')
for p in ['data', 'data/processed', 'data/V1.11', 'data/accel', 'data/gyro']:
    print(f'{p:16s} exists: {(ROOT / p).exists()}')
```
