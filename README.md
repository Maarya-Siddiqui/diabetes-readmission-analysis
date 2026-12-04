# CPS803 A4 – Diabetes Dataset Clustering

## Overview

This project performs data preprocessing and clustering on the **UCI Diabetes 130-US Hospitals for Years 1999–2008** dataset using Python. The implementation uses MiniBatch K-Means clustering to identify patterns and groupings within the dataset.

The dataset is retrieved directly from the UCI Machine Learning Repository using the `ucimlrepo` package.

## 1. Requirements

Ensure that Python 3.11 or later is installed on your system.

The following Python libraries are required to run `a4.py`:

| Library | Purpose |
|---|---|
| `ucimlrepo` | Retrieves the dataset from the UCI Machine Learning Repository |
| `pandas` | Data manipulation and analysis |
| `numpy` | Numerical operations |
| `scikit-learn` | Data preprocessing, feature selection, clustering, and evaluation |
| `scipy` | Statistical analysis using the chi-square test |

## 2. Installation and Setup

### Installation

Run the following command to install all required Python libraries:

```bash
python3 -m pip install ucimlrepo pandas numpy scikit-learn scipy
```

Alternatively, install the dependencies individually:

```bash
python3 -m pip install ucimlrepo
python3 -m pip install pandas
python3 -m pip install numpy
python3 -m pip install scikit-learn
python3 -m pip install scipy
```

### Verify Installation

To verify that all required libraries have been installed successfully, run:

```bash
python3 -c "import ucimlrepo, pandas, numpy, sklearn, scipy; print('All dependencies installed successfully!')"
```

If successful, the terminal will display:

```text
All dependencies installed successfully!
```

## 3. Running the Program

Once all dependencies have been installed, ensure that you are in the directory containing `a4.py`.

Execute the program using:

```bash
python3 a4.py
```

The program will retrieve the diabetes dataset directly from the UCI Machine Learning Repository and execute the preprocessing, feature selection, clustering, and evaluation procedures implemented in the script.

**Note:** An active internet connection is required to retrieve the dataset from the UCI Machine Learning Repository.

