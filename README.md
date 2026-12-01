# PUSL3123 Assessment 1: CIFAR-10 MLP / CNN / Regularisation / Width-Depth

## Contents
| File | Purpose |
|---|---|
| `00_setup.ipynb` | Data download check, fixed 45k/5k split (`split.npy`), normalisation statistics |
| `Exercise1_MLP.ipynb` | MLP (3 trainable layers) + 3-seed check |
| `Exercise2_CNN.ipynb` | CNN (3 trainable layers), MLP vs CNN comparison + 3-seed check |
| `Exercise3_Regularisation.ipynb` | Dropout, data augmentation (translation / rotation / translation+flip), combined; 3 seeds |
| `Exercise4_Width_Depth.ipynb` | 3 widths x 3 depths; 3 seeds |
| `split.npy` | Shared train/validation permutation (seed 42): first 45,000 indices = train, last 5,000 = validation |
| `requirements.txt` | Library versions used |

## Environment
Google Colab, GPU runtime (Tesla T4), Python 3.13, torch 2.14.1, torchvision 0.29.1, numpy 2.4.6, pandas 2.2.3, matplotlib (Colab default). CIFAR-10 is downloaded automatically by `torchvision.datasets.CIFAR10` into `/content/data`.

## How to reproduce
1. Create the Drive folder `MyDrive/pusl3123-a1` and place all files from this ZIP in it (`split.npy` is required; `results/` and `figures/` are created automatically).
2. Open each notebook in Colab, set the runtime to GPU, and use Runtime > Run all. Each notebook mounts Drive and changes into `/content/drive/MyDrive/pusl3123-a1`; edit `PROJECT` / the `os.chdir` path if your folder is named differently.
3. Run order: `00_setup` (optional, split already provided) -> Exercise 1 -> 2 -> 3 -> 4. Exercise 2 reuses the MLP seed runs saved by Exercise 1 when present.
4. Per-run results are cached as JSON in `results/`; a disconnected session resumes from the last completed run. Delete a JSON file to force a rerun.

## Protocol (identical across exercises)
Standard CIFAR-10 partitions (50,000 train / 10,000 test). Training images are split once into 45,000 train / 5,000 validation. Per-channel normalisation from the 45,000 training images. Cross-entropy, Adam (lr 1e-3), batch 128, 30 epochs, best-validation-loss checkpoint. Seeds 42, 43, 44 (cuDNN deterministic mode; tiny GPU non-determinism is possible). The test set is scored only and never used for training, tuning or model selection.

## Approximate runtime (T4)
Exercise 1: ~20 min; Exercise 2: ~25 min; Exercise 3: ~2 h (optional 60-epoch check +1 h); Exercise 4: ~1.5 h.
