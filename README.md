# HDCL-ETD: Hybrid Deep Convolutional Learning Framework for Enhanced Threat Detection

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX)
![Python](https://img.shields.io/badge/Python-3.10-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2.2-ee4c2c)
![License](https://img.shields.io/badge/License-MIT-green)

Official implementation of the paper:

> **Towards Attribute Reduction with Fine-Grained Deep Representation Learning-based Threat Detection Approach for Cybersecurity Environments**
> Abdullah Mohammed Al Fatais, Ali Saeed Almuflih, Naif Almakayeel, Azeem Hafiz P A
> Department of Industrial Engineering, College of Engineering, King Khalid University, Abha, Saudi Arabia

HDCL-ETD is a privacy-aware intrusion detection framework. It combines a **hybrid feature-selection strategy** (Information Gain, Chi-squared, RFE, Mean Absolute Deviation and Dispersion Ratio) with a **CNN-LSTM classifier**, trained with **federated learning (FedAvg)**. It is evaluated on the **ToN-IoT** and **CICIDS2017** datasets.

---

## Framework Overview

```
Raw traffic ─► 70:30 stratified split ─► Cleaning + Z-score (fitted on train only)
            ─► Hybrid feature selection (IG + Chi² + RFE + MAD + DR, equal-weight fusion)
            ─► Top-k features (28 ToN-IoT / 26 CICIDS2017)
            ─► Sequences of 10 consecutive records
            ─► CNN (spatial) ─► LSTM (temporal) ─► Softmax
            ─► Federated training: 10 clients · non-IID · FedAvg · 10 rounds
            ─► Evaluation: Accuracy, Precision, Recall, F-measure, ROC-AUC
```

| Component | Details |
|---|---|
| Preprocessing | Categorical encoding, Inf/NaN cleaning, removal of constant columns, Z-score standardisation. All statistics are fitted on the training split only, so there is no leakage. |
| Feature selection | Five scores, each min-max normalised and averaged with equal weights: F<sub>j</sub> = (1/5) Σ S′<sub>ij</sub> |
| CNN | 2 × Conv1D (32, 64 filters, kernel 3), ReLU, MaxPooling, applied to each time step |
| LSTM | 1 layer, 64 hidden units, sequence length 10 |
| Classifier | Fully connected layer + Softmax, categorical cross-entropy loss |
| Federated learning | FedAvg, 10 clients, 10 rounds, 2 local epochs, participation rate 1, non-IID (Dirichlet) split, aggregation weighted by client sample counts |

---

## Repository Structure

```
HDCL-ETD/
├── Data/
│   └── Source/
│       ├── ToN-IoT/              # place ToN-IoT CSV file(s) here
│       └── CICIDS2017/           # place CICIDS2017 CSV file(s) here
├── Results/                      # created automatically
├── main.py                       # configuration (hyperparameters) + entry point
├── data.py                       # loading, cleaning, splitting, Z-score, sequence construction
├── feature_selection.py          # hybrid feature selection (IG, Chi², RFE, MAD, DR)
├── model.py                      # CNN-LSTM, plus CNN-only and LSTM-only baselines
├── train.py                      # centralized training and federated training (FedAvg)
├── evaluate.py                   # metrics, confusion matrices, PR/ROC curves, efficiency
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Installation

Tested environment from the paper: Python 3.10.14, PyTorch 2.2.2, CUDA 12.1, NVIDIA RTX 3080 (10 GB), 32 GB RAM, Windows 11.

```bash
git clone https://github.com/<your-username>/HDCL-ETD.git
cd HDCL-ETD

# (optional) create an environment
conda create -n hdcl-etd python=3.10 -y
conda activate hdcl-etd

# PyTorch with CUDA 12.1
pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cu121

# remaining dependencies
pip install -r requirements.txt
```

The code also runs on CPU. The device is selected automatically.

---

## Datasets

The datasets are **not redistributed** in this repository. Download them from their official sources:

| Dataset | Source | Classes used |
|---|---|---|
| ToN-IoT (network data) | https://research.unsw.edu.au/projects/toniot-datasets | Normal, MiTM, DoS, DDoS, Password, Injection, XSS, Ransomware, Backdoor (119,957 samples) |
| CICIDS2017 | https://www.unb.ca/cic/datasets/ids-2017.html (the paper uses the Kaggle release) | BruteForce, DoS, WebAttacks, Infiltration, Bot, DDoS, PortScan (2,500 per class, 17,500 samples) |

Put the CSV files in the folders shown above. Every `*.csv` file in a folder, including subfolders, is loaded and combined.

**Label columns.** The label column is detected automatically:
- ToN-IoT: `type` (multi-class). The binary `label` column is dropped.
- CICIDS2017: `Attack Type` or `Label`. Benign traffic is excluded, and at most 2,500 samples per class are kept.

If your files use different column names, edit the `DATASETS` dictionary in `main.py`.

---

## Usage

### Proposed HDCL-ETD (federated)

```bash
python main.py --dataset toniot     --mode federated
python main.py --dataset cicids2017 --mode federated
```

### Centralized training (50 epochs)

```bash
python main.py --dataset toniot --mode centralized
```

### Ablation study

```bash
python main.py --dataset toniot --model lstm              # LSTM-only
python main.py --dataset toniot --model cnn               # CNN-only
python main.py --dataset toniot --fs none                 # CNN-LSTM without feature selection
python main.py --dataset toniot --fs mad                  # single selector: ig | chi2 | rfe | mad | dr | l1 | rf | et
python main.py --dataset toniot --no-zscore               # hybrid selection without Z-score
```

### Command-line arguments

| Argument | Options | Default |
|---|---|---|
| `--dataset` | `toniot`, `cicids2017` | required |
| `--mode` | `federated`, `centralized` | `federated` |
| `--model` | `cnn_lstm`, `cnn`, `lstm` | `cnn_lstm` |
| `--fs` | `hybrid`, `none`, `ig`, `chi2`, `rfe`, `mad`, `dr`, `l1`, `rf`, `et` | `hybrid` |
| `--no-zscore` | flag | off |
| `--device` | `cuda`, `cpu` | auto |

All hyperparameters are in the `CONFIG` dictionary at the top of `main.py`.

---

## Hyperparameters

| Component | Parameter | Value |
|---|---|---|
| CNN | Convolutional layers / filters / kernel size | 2 / 32, 64 / 3 × 1 |
| CNN | Activation / pooling | ReLU / Max pooling |
| LSTM | Layers / hidden units / sequence length | 1 / 64 / 10 time steps |
| Classifier | Output activation / loss | Softmax / categorical cross-entropy |
| Training | Optimizer / learning rate / batch size | Adam / 0.001 / 128 |
| Training | Epochs (centralized) / random seed | 50 / 42 |
| Federated | Clients / rounds / local epochs | 10 / 10 / 2 |
| Federated | Aggregation / participation rate | FedAvg (weighted by sample counts) / 1.0 |
| Federated | Data distribution / initialisation | Non-IID / random |
| Split | Train : Test | 70 : 30 (stratified) |

---

## Outputs

Each run writes to `Results/<dataset>_<mode>_<model>_fs-<method>[_noz]/`:

| File | Content |
|---|---|
| `metrics_training.csv`, `metrics_testing.csv` | Per-class Accuracy, Precision, Recall, F-measure and AUC, plus the average (layout of Tables 4 and 7) |
| `confusion_training.png`, `confusion_testing.png` | Confusion matrices |
| `training_pr.png`, `testing_pr.png`, `training_roc.png`, `testing_roc.png` | Precision-recall and ROC curves |
| `feature_ranking.csv` | Raw and normalised score from each selector, fused score, rank |
| `selected_features.txt` | Names of the selected features |
| `training_log.csv` | Per-epoch (centralized) or per-round (federated) log |
| `summary.json` | Overall metrics, ROC-AUC, training time, inference time per sample, parameter count, communication cost per round |
| `model.pt` | Trained global model weights |

---

## Reported Results (testing phase, 30%)

| Dataset | Accuracy | Precision | Recall | F-measure | AUC |
|---|---|---|---|---|---|
| ToN-IoT | 99.45 | 93.57 | 88.69 | 90.14 | 94.12 |
| CICIDS2017 | 99.23 | 97.30 | 97.29 | 97.29 | 98.42 |

---

## Implementation Notes

The paper does not specify the following details; this implementation uses these choices:

- **Sequence construction:** after the train/test split, each subset keeps the original record order. Windows of 10 consecutive records are built with stride 1, and each window takes the label of its last record. In federated mode, each client builds sequences from its own local records only.
- **Chi-squared, MAD and Dispersion Ratio** are computed on a min-max scaled copy of the training data, because chi-squared needs non-negative values. The Dispersion Ratio is the arithmetic mean divided by the geometric mean.
- **RFE** uses a Random Forest estimator and removes one feature per step. Its ranking is converted to a score.
- **Non-IID partition:** Dirichlet distribution with α = 0.5.
- **Per-class "AUC Score"** follows the paper's tables and is computed from one-vs-rest predicted labels. The probability-based macro ROC-AUC is also reported in `summary.json`.
- For faster feature selection on large training sets, set `FS_MAX_SAMPLES` in `main.py`. The default is to use all samples.

---

## Citation

If you use this code, please cite the paper and this software release:

```bibtex
@article{alfatais_hdcletd,
  title   = {Towards Attribute Reduction with Fine-Grained Deep Representation Learning-based Threat Detection Approach for Cybersecurity Environments},
  author  = {Al Fatais, Abdullah Mohammed and Almuflih, Ali Saeed and Almakayeel, Naif and Hafiz P A, Azeem},
  journal = {<Journal Name>},
  year    = {<Year>},
  doi     = {<Paper DOI>}
}

@software{hdcletd_code,
  author    = {Al Fatais, Abdullah Mohammed and Almuflih, Ali Saeed and Almakayeel, Naif and Hafiz P A, Azeem},
  title     = {HDCL-ETD: Hybrid Deep Convolutional Learning Framework for Enhanced Threat Detection - Source Code},
  version   = {v1.0.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.XXXXXXX},
  url       = {https://doi.org/10.5281/zenodo.XXXXXXX}
}
```

---

## License

This project is released under the [MIT License](LICENSE).
The ToN-IoT and CICIDS2017 datasets are subject to their own licenses and terms of use.

## Contact

Corresponding author: **Naif Almakayeel** — halmakaeel@kku.edu.sa
Department of Industrial Engineering, College of Engineering, King Khalid University, Abha 61421, Saudi Arabia
