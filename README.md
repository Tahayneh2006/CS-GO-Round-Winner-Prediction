# CS:GO Round Winner Classification

An end-to-end deep learning pipeline built with TensorFlow/Keras and Scikit-Learn to predict the winning team (**Terrorist** vs. **Counter-Terrorist**) of a Counter-Strike: Global Offensive round from in-game match snapshots downloaded from Kaggle made by "christianlillelund".

## Dataset & Preprocessing
* **Source:** [CS:GO Round Winner Classification (Kaggle)](https://www.kaggle.com/datasets/christianlillelund/csgo-round-winner-classification) (`csgo_round_snapshots.csv` — excluded from the repository; place it in the project root before running).
* **Encoding & Cleaning:** Maps `round_winner` to binary (`T = 0`, `CT = 1`), one-hot encodes the 8 competitive maps, and drops missing values, yielding **103 input features** across **122,410 snapshots**.
* **Splitting & Scaling:** Stratified `80% / 20%` train/test split (`97,928` train / `24,482` test, `random_state=42`) with `StandardScaler` fit exclusively on the training set to prevent data leakage.

## Model Architecture & Training
* **Network:** `Input(103)` → `Dense(128, gelu)` → `Dense(64, gelu)` → `Dense(2, softmax)`
* **Optimization:** Adam (`lr=0.00125`), `SparseCategoricalCrossentropy`, batch size `256`, `20%` validation split.
* **Regularization:** `EarlyStopping` monitoring `val_loss` (`patience=10`, `restore_best_weights=True`). Training stopped at **Epoch 21** and restored the best weights from **Epoch 11** (`val_loss: 0.4102`, `val_accuracy: 80.90%`).

## Evaluation Results (Test Set — 24,482 Snapshots)

| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **T Win (0)** | 0.80 | 0.81 | 0.81 | 12,481 |
| **CT Win (1)** | 0.80 | 0.79 | 0.80 | 12,001 |
| **Overall / Weighted Avg** | **0.80** | **0.80** | **0.80** | **24,482** |
