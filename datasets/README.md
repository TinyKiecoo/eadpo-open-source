# Dataset Placeholders

The processed NumPy arrays used by the experiments are not redistributed in this public repository to avoid potential dataset-license restrictions.

Each expected data file is represented by a small placeholder:

- `train.npy.placeholder`
- `test.npy.placeholder`
- `label.npy.placeholder`

After obtaining the corresponding benchmark datasets from their official sources, regenerate the processed arrays or place them at the path shown inside each placeholder file, removing the `.placeholder` suffix.

Local `datasets/**/*.npy` files are ignored by Git so that restricted or large data files are not accidentally committed.
