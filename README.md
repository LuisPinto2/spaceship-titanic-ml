# Spaceship Titanic — Feature Engineering & Classification Pipeline

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Academic Project](https://img.shields.io/badge/Academic--Project-FCUL--2026-blue)](#academic-context--attribution)
[![Grade](https://img.shields.io/static/v1?label=Grade&message=18%20/%2020&color=brightgreen)](#academic-context--attribution)
[![Language](https://img.shields.io/badge/Language-Python%203-blue)](#technical-specifications--architecture)
[![Focus](https://img.shields.io/static/v1?label=Focus&message=Data%20Science%20%7C%20Classification&color=orange)](#technical-specifications--architecture)

An end-to-end Machine Learning pipeline and data engineering solution built in Python to predict passenger transport outcomes following the _Spaceship Titanic_ collision in the year 2912.

> **Academic Context & Portfolio Preservation**: Developed in 2026 as a core project for the **Introduction to Machine Learning** (_Introdução à Aprendizagem Automática_) course — within the BSc in Software Engineering program at the Faculty of Sciences of the University of Lisbon (FCUL). The project was delivered after rigorous validation, achieving a final grade of 18.0 / 20. This codebase was refactored and professionalized for portfolio preservation, clean documentation, and compliance with industry standards.

---

## Technical Specifications & Architecture

- **End-to-End ML Pipeline:** Decoupled data execution flow covering Exploratory Data Analysis (EDA), domain-specific feature engineering, missing value imputation, and model hyperparameter tuning.
- **Exploratory Data Analysis (`seaborn`, `matplotlib`):** Statistical analysis of class distribution, collinearity matrices, non-linear relationships, and spatial cabin distributions.
- **Advanced Feature Engineering:** Deconstruction of complex string identifiers (`Cabin`, `PassengerId`) and non-linear log transformations ($`\log(x + 1)`$) to handle long-tailed spending distributions.
- **Cross-Validation & Leakage Prevention:** Enforced strict pipeline boundaries using `scikit-learn` transformers to prevent data leakage between training and validation folds during imputation and target encoding.
- **Model Evaluation:** Supervised binary classification benchmark comparing tree-based ensembles (Random Forest, Gradient Boosting) against regularized linear baselines.

---

## System Overview

The pipeline coordinates four sequential analytical layers operating on tabular record data (~13,000 samples):

1. **Exploratory Analysis Layer:** Assesses missingness patterns, target balance (~50/50 split), and multivariate correlation across passenger spending categories (`RoomService`, `FoodCourt`, `ShoppingMall`, `Spa`, `VRDeck`).
2. **Preprocessing & Feature Engineering:** Extracts spatial components (`Deck`, `Num`, `Side`) from `Cabin`, isolates group structures from `PassengerId`, and derives aggregated spending flags (`TotalSpending`, `ZeroSpending`).
3. **Iterative Imputation Engine:** Applies group-based and domain-aware statistical imputation strategies for missing demographics and amenities spending rather than naïve global mean/median filling.
4. **Model Tuning & Validation Layer:** Executes stratified K-Fold cross-validation and hyperparameter optimization to evaluate out-of-fold generalization performance and generate final predictions (`submission_spaceship_titanic.csv`).

---

## Technical Challenges & Data Engineering

Building a production-ready Machine Learning pipeline requires strict control over transformation boundaries and feature distributions:

1. **Target Leakage in Group-Level Features**
    - _The Challenge:_ Deriving family or group-based features from composite attributes (`PassengerId`, `Name`) risks leaking target information from validation folds into the training pipeline.
    - _The Resolution:_ Wrapped all custom transformations into isolated, fit-transform `scikit-learn` Pipeline objects, ensuring metrics were derived exclusively within training sets before transforming validation folds.

2. **Extreme Skewness & Zero-Inflation in Amenities**
    - _The Challenge:_ Passenger spending features exhibited long-tailed, highly skewed distributions with extreme zero-inflation driven by passengers in Cryogenic Sleep (`CryoSleep`).
    - _The Resolution:_ Engineered boolean indicator flags (`IsInCryoSleep`, `HasSpentMoney`) in conjunction with non-linear logarithmic transformations ($\log(x + 1)$) to stabilize variance across numerical models.

---

## How to View the Project

This repository is structured for direct code review, data exploration, and visualization directly on GitHub:

- **Interactive Notebooks:** Navigate to the [`notebooks/`](./notebooks) directory to inspect the full data science workflow, visual EDA, and model evaluations:
    - [`spaceship_titanic_en.ipynb`](./notebooks/spaceship_titanic_en.ipynb) — **English Version**
    - [`spaceship_titanic_pt.ipynb`](./notebooks/spaceship_titanic_pt.ipynb) — **Versão em Português**
- **Rendered Outputs:** All notebooks include pre-rendered plot outputs, training logs, and feature importances for immediate online preview without needing local execution.

---

## Repository Structure

```text
SPACESHIP-TITANIC-ML/
├── data/
│   ├── processed/
│   │   └── submission_spaceship_titanic.csv  # Final generated predictions for submission
│   └── raw/
│       ├── space_ex_o1.csv                   # Exercise 1 feature splits
│       ├── space_ex_o1_y.csv                 # Exercise 1 target labels
│       ├── space_ex_o2.csv                   # Exercise 2 feature splits
│       ├── space_ex_o2_y.csv                 # Exercise 2 target labels
│       ├── space_ex_o3.csv                   # Exercise 3 feature splits
│       ├── space_ex_o3_y.csv                 # Exercise 3 target labels
│       ├── spaceship_data.csv                # Primary raw passenger dataset
│       └── test.csv                          # Out-of-sample evaluation dataset
├── notebooks/
│   ├── spaceship_titanic_en.ipynb            # Main analysis & modeling pipeline (English)
│   └── spaceship_titanic_pt.ipynb            # Main analysis & modeling pipeline (Portuguese)
├── .gitignore                                # Build exclusions and temporary file filters
├── LICENSE                                   # Project license
└── README.md                                 # Project documentation
```

## Academic Context & Attribution

- **Core Implementation & Data Architecture:** Developed by **Luís Pinto** and project teammates.
- **Academic Origin & Timeline:** Created in **2026** for the _Introduction to Machine Learning_ (_Introdução à Aprendizagem Automática_) course at the **Faculty of Sciences, University of Lisbon (FCUL)**.
- **Evaluation:** Achieved a final evaluation grade of **18.0 / 20**.
- **Dataset Source:** Provided via Kaggle's _Spaceship Titanic_ competition dataset.
- **Compliance:** Prepared for public portfolio presentation in accordance with academic guidelines and data protection standards.

---

## Academic Integrity Notice & Intellectual Property

- **Notice on Academic Integrity & IP**: This repository is published purely for portfolio preservation, technical demonstration, and educational purposes.
    - **For Current Students**: While the project license legally permits viewing and learning from this codebase, copying, modifying, or submitting any part of this code for official university coursework strictly violates the Academic Integrity Regulations of the Faculty of Sciences of the University of Lisbon (FCUL) and constitutes academic dishonesty/plagiarism.

**Disclaimer**: The author holds no responsibility for any misuse or academic misconduct committed by third parties.

---

## License

Distributed under the [MIT License](LICENSE).
