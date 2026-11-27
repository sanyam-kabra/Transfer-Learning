# EDANN: Earthquake Magnitude Prediction Using Transfer Learning

**Extended Domain Adversarial Network (E-DANN) for Earthquake Early
Warning Magnitude Prediction**

This repository contains experiments for transferring
earthquake-magnitude prediction models from **Japan (source domain)** to
**India (target domain)** using gradient-boosted tree leaf
representations and domain-adversarial neural networks.

> **Research prototype:** This project is an academic research
> implementation, not a production earthquake early-warning or public
> alerting system.

## Overview

Earthquake Early Warning Systems aim to estimate useful event
information from the first-arriving seismic waves, before stronger
shaking reaches more distant locations. This project investigates
whether knowledge learned from a relatively data-rich seismic region
(Japan) can improve magnitude prediction in a data-scarce region
(India).

The model uses tabular features extracted from the first **three seconds
of the P-wave**. A gradient-boosted tree model converts each event into
a sequence of leaf indices. Trainable embeddings are learned for those
leaves, and a Domain-Adversarial Neural Network (DANN) is trained to
retain magnitude-related information while reducing region-specific
information.

The main experiment notebook is:

-   [`Allmetrics2.ipynb`](Allmetrics2.ipynb)

## Research objective

The central problem is **cross-region domain shift**. Japan and India
differ in tectonic setting, source mechanisms, crustal structure,
attenuation, local geology and seismic recording networks. A model
trained on Japanese observations may therefore not generalise directly
to Indian events.

The project explores transfer learning from Japan to India while using
the limited labelled Indian data for adaptation.

## Input features

The report describes 12 features extracted from the initial P-wave
window:

1.  `Tau_c`
2.  `PI_v`
3.  `T_va`
4.  RSSC velocity
5.  CAV
6.  CAD
7.  ID2
8.  IV2
9.  Arias intensity (UD)
10. PGV (UD, 3 s)
11. PGD (UD, 3 s)
12. PGA (UD, 3 s)

The notebook reads the feature names from `RAW_FEATURES` in `config.py`.
Ensure that the CSV column names and the configuration match your actual
dataset. The target column is configured through `TARGET`.

## Methodology

### 1. Gradient-boosted tree models

The notebook supports three tree-boosting backends:

-   XGBoost
-   LightGBM
-   CatBoost

It includes standard source-to-target baseline experiments and an
optional mean-prediction ensemble of selected baseline models.

### 2. Tree-leaf representation

For each event, the trained tree model returns one leaf index per tree.
The notebook compacts the leaf IDs per tree and maps them to trainable
embedding vectors. The embeddings are combined and projected into a
shared representation.

**Implementation note:** The current notebook's `LeafEmbedder` uses leaf
embeddings followed by flattening and a linear projection. The report
describes a broader E-DANN design with tree-identity information, a
Transformer encoder and attention pooling. Do not assume that every
component in the report's conceptual architecture is present in the
currently committed notebook.

### 3. Domain-Adversarial Neural Network

The DANN has two learning objectives:

-   **Task objective:** predict magnitude-related residuals.
-   **Domain objective:** distinguish source-domain (Japan) samples from
    target-domain (India) samples.

A Gradient Reversal Layer (GRL) passes representations unchanged during
the forward pass and reverses/scales the domain gradient during
backpropagation. This encourages the learned representation to be less
domain-specific while retaining information useful for the task.

### 4. Transferable neural-network residual head

The notebook also supports optional Japan-pretrained neural-network
heads followed by India-stage fine-tuning. Freeze/unfreeze settings are
configurable independently for the XGBoost, LightGBM and CatBoost
variants.

### 5. Experiment variants

The first code cell of the notebook contains switches for:

-   XGBoost, LightGBM and CatBoost baselines
-   An optional baseline prediction ensemble
-   XGBoost + DANN, LightGBM + DANN and CatBoost + DANN
-   The corresponding DANN + neural-network-head variants
-   Freeze/unfreeze behaviour during India transfer

## Repository contents

``` text
Transfer-Learning/
└── Allmetrics2.ipynb
```

The current GitHub repository listing contains the experiment notebook.
The notebook also imports `config.py` and expects dataset CSV files;
those supporting files must be supplied separately before the experiment
can run.

## Requirements

The notebook imports the following Python packages:

-   Python 3
-   NumPy
-   pandas
-   Matplotlib
-   PyTorch
-   scikit-learn
-   LightGBM
-   XGBoost
-   CatBoost

Install the packages with:

``` bash
pip install numpy pandas matplotlib torch scikit-learn lightgbm xgboost catboost jupyter
```

For GPU execution, install the PyTorch build appropriate for your CUDA
environment from the [official PyTorch installation
guide](https://pytorch.org/get-started/locally/). The notebook
automatically selects CUDA when available and otherwise uses CPU.

## Data and configuration

The notebook imports these settings from `config.py`:

-   `SEED`: random seed
-   `TARGET`: target magnitude column
-   `RAW_FEATURES`: list of input feature columns
-   `JAPAN_TRAIN_CSV`, `JAPAN_VAL_CSV`, `JAPAN_TEST_CSV`
-   `INDIA_TRAIN_CSV`, `INDIA_VAL_CSV`, `INDIA_TEST_CSV`
-   `OUTPUT_DIR`: output directory

Create a `config.py` file in the notebook's working directory and define
these variables using the paths and column names in your dataset. For
example, the structure should be:

``` python
from pathlib import Path

SEED = 42
TARGET = "your_magnitude_column"

RAW_FEATURES = [
    # Add the 12 feature column names exactly as they appear in your CSV files.
]

DATA_DIR = Path("data")

JAPAN_TRAIN_CSV = DATA_DIR / "japan_train.csv"
JAPAN_VAL_CSV = DATA_DIR / "japan_validation.csv"
JAPAN_TEST_CSV = DATA_DIR / "japan_test.csv"

INDIA_TRAIN_CSV = DATA_DIR / "india_train.csv"
INDIA_VAL_CSV = DATA_DIR / "india_validation.csv"
INDIA_TEST_CSV = DATA_DIR / "india_test.csv"

OUTPUT_DIR = Path("results")
```

Replace the example target name, feature list and paths with the actual
dataset schema. The example is a configuration template, not a file
currently included in the repository.

### Expected data format

Provide six CSV files: train, validation and test splits for each
region. Each CSV must contain:

-   Every column named in `RAW_FEATURES`
-   The target column named in `TARGET`
-   No missing values in those required columns (the notebook raises an
    error rather than imputing them)

Keep the supplied splits intact: the notebook loads the train,
validation and test CSVs separately and does not create new splits.

**Data availability:** The dataset CSVs and `config.py` are not present
in the current public repository listing. Add or provide them
separately, subject to the dataset's access and redistribution terms.

## Running the experiments

1.  Clone the repository:

    ``` bash
    git clone https://github.com/sanyam-kabra/Transfer-Learning.git
    cd Transfer-Learning
    ```

2.  Install the Python dependencies:

    ``` bash
    pip install numpy pandas matplotlib torch scikit-learn lightgbm xgboost catboost jupyter
    ```

3.  Add the six dataset CSVs and create `config.py` as described above.

4.  Start Jupyter:

    ``` bash
    jupyter notebook
    ```

5.  Open `Allmetrics2.ipynb`.

6.  Review the experiment switches and freeze/unfreeze maps in the first
    code cell. Enable only the experiments you want to run.

7.  Run the notebook cells in order.

The notebook writes experiment outputs under:

``` text
results/transfer_experiments/
```

The exact files generated depend on the enabled experiment switches.

## Reported results

The accompanying B.Tech project report reports the following results for
the selected **LightGBM + DANN + neural-network head** configuration:

  Evaluation                                                    Reported result
  ----------------------------------------------------------- -----------------
  India test accuracy at magnitude \> 4.5                                76.36%
  India test accuracy at magnitude \> 5.5                                70.00%
  Average India test accuracy                                        **73.18%**
  Best tree baseline average India test accuracy (CatBoost)              71.82%

The average is calculated from the event-classification accuracies at
magnitude thresholds 4.5 and 5.5. The reported improvement over the best
tree baseline is **1.36 percentage points**.

The report also notes that:

-   Average Japan test accuracy for LightGBM + DANN + NN head was
    81.73%, compared with 83.49% for the LightGBM baseline.
-   Regression metrics (MAE, RMSE and R²) remained slightly better for
    the tree baselines.
-   The India test split contained 110 events, and the reported
    comparison came from a single run.

These are results reported in the project report; they should not be
interpreted as a guarantee that a fresh run of the current notebook will
reproduce the same values. Dataset versions, configuration, random seed
and experiment settings affect results.

## Limitations

-   The Indian labelled dataset is much smaller than the Japanese source
    dataset.
-   The reported target-domain improvement is modest and comes from a
    single evaluation run.
-   Repeated runs, multiple random seeds and confidence intervals are
    needed to establish robustness.
-   Better event-classification accuracy does not by itself establish
    operational early-warning performance.
-   The system has not been established as a deployed warning service
    and should not be used as the sole basis for real-world safety
    decisions.

## Future work

The project report identifies several directions for further work:

-   Expand the labelled Indian earthquake dataset.
-   Repeat experiments with multiple random seeds and report confidence
    intervals.
-   Investigate sensor adaptability and pseudo-feature strategies for
    networks with different feature sets.
-   Tune the adversarial weight, training schedule and freeze/unfreeze
    choices.
-   Compare against additional tabular neural architectures, including
    FT-Transformer and TabTransformer.
-   Explore waveform-based inputs when compute and latency constraints
    permit.
-   Evaluate alert latency, calibration, robustness to missing/noisy
    measurements and performance across more magnitudes and station
    conditions.

## References

The methodology draws on research in transfer learning,
domain-adversarial learning, gradient-boosted trees and earthquake early
warning. Key references include:

1.  Ganin, Y. et al. (2016). *Domain-Adversarial Training of Neural
    Networks*. Journal of Machine Learning Research, 17(59), 1--35.
2.  Ke, G. et al. (2017). *LightGBM: A Highly Efficient Gradient
    Boosting Decision Tree*. NeurIPS.
3.  Chen, T. & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting
    System*. KDD.
4.  Pan, S. J. & Yang, Q. (2010). *A Survey on Transfer Learning*. IEEE
    Transactions on Knowledge and Data Engineering, 22, 1345--1359.
5.  Weiss, K., Khoshgoftaar, T. & Wang, D. (2016). *A Survey of Transfer
    Learning*. Journal of Big Data, 3, 1--40.

See the accompanying B.Tech project report for the complete
bibliography.

## Authors

-   **Dhruv Mishra** --- B23CS1090
-   **Sanyam Kabra** --- B23CS1063

**Guide:** Prof. Anushka Joshi\
**Department:** Computer Science and Engineering\
**Institution:** Indian Institute of Technology Jodhpur

## Disclaimer

This repository is intended for academic and research purposes. It
presents experiments in earthquake magnitude estimation and cross-domain
transfer learning. It is not a certified Earthquake Early Warning
System, and its outputs must not be treated as official alerts or relied
upon for emergency decisions.
