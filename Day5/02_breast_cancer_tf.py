"""
End-to-End TensorFlow / Keras Lifecycle : Breast Cancer Classification
====================================================================
Steps covered:
1. Load Breast Cancer Wisconsin dataset & inject realistic missing values (NaNs)
   to practice basic data cleaning.
2. Split into Train, Validation, and Test sets BEFORE scaling (prevents leakage).
3. Impute missing values and standardize features using ONLY training statistics.
4. Build a shallow TensorFlow/Keras Sequential neural network and train with mini-batches.
5. Evaluate on the held-out Test set and run predictions on sample patients.

TensorFlow/Keras vs. PyTorch Key Differences (see 02_breast_cancer.py):
- Model      : `tf.keras.Sequential` vs. subclassing `nn.Module` (`forward`)
- Data batch : `model.fit(..., batch_size=32)` vs. explicit `TensorDataset` + `DataLoader`
- Training   : `model.compile()` + `model.fit()` vs. manual 5-step loop (`zero_grad`, `backward`, `step`)
- Loss/Logits: `tf.keras.losses.BinaryCrossentropy(from_logits=True)` vs. `nn.BCEWithLogitsLoss()`
- Inference  : `model.predict(..., verbose=0)` vs. `model.eval()` + `with torch.no_grad():`
"""

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import tensorflow as tf


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducible results."""
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def prepare_data(seed: int = 42):
    """Load, clean, split, and standardize the dataset cleanly."""
    # 1. Load dataset into a DataFrame using the same 5 features
    raw = load_breast_cancer()
    selected_cols = [
        "mean radius",
        "mean texture",
        "mean perimeter",
        "mean area",
        "mean smoothness",
    ]
    df = pd.DataFrame(raw.data, columns=raw.feature_names)[selected_cols].copy()
    df["target"] = raw.target  # 0 = malignant, 1 = benign

    # Inject a few realistic missing values (NaNs) to demonstrate cleaning
    rng = np.random.default_rng(seed)
    na_rows = rng.choice(df.index, size=8, replace=False)
    df.loc[na_rows[:4], "mean radius"] = np.nan
    df.loc[na_rows[4:], "mean texture"] = np.nan

    print(
        f"Initial shape: {df.shape} | Missing values before cleaning:\n"
        f"{df.isna().sum()[df.isna().sum() > 0]}"
    )

    # Drop exact duplicate rows if any exist
    df = df.drop_duplicates().reset_index(drop=True)

    X = df.drop(columns=["target"]).values.astype(np.float32)
    y = df["target"].values.astype(np.float32).reshape(-1, 1)

    # 2. Split FIRST (60% Train, 20% Val, 20% Test) so test data never leaks
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.20, random_state=seed, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, random_state=seed, stratify=y_temp
    )

    # 3. Impute missing values using ONLY training medians (avoids leakage)
    train_medians = np.nanmedian(X_train, axis=0)
    for col_idx in range(X_train.shape[1]):
        med = train_medians[col_idx]
        X_train[np.isnan(X_train[:, col_idx]), col_idx] = med
        X_val[np.isnan(X_val[:, col_idx]), col_idx] = med
        X_test[np.isnan(X_test[:, col_idx]), col_idx] = med

    # 4. Standardize features (fit scaler ONLY on X_train)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train).astype(np.float32)
    X_val_scaled = scaler.transform(X_val).astype(np.float32)
    X_test_scaled = scaler.transform(X_test).astype(np.float32)

    print(
        f"Split shapes -> Train: {X_train_scaled.shape}, "
        f"Val: {X_val_scaled.shape}, Test: {X_test_scaled.shape}"
    )
    return X_train_scaled, y_train, X_val_scaled, y_val, X_test_scaled, y_test, scaler, selected_cols


def build_shallow_net(input_dim: int, hidden_dim: int = 16) -> tf.keras.Model:
    """Build a 1-hidden-layer Keras Sequential model outputting raw logits."""
    model = tf.keras.Sequential(
        [
            tf.keras.Input(shape=(input_dim,)),
            tf.keras.layers.Dense(hidden_dim, activation="relu"),
            tf.keras.layers.Dense(1),  # raw logit (Sigmoid applied by loss / tf.sigmoid)
        ]
    )
    return model


def train_model(
    model: tf.keras.Model,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 60,
    batch_size: int = 32,
    lr: float = 0.01,
) -> tf.keras.Model:
    """Compile and train the Keras model using mini-batches."""
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss=tf.keras.losses.BinaryCrossentropy(from_logits=True),
        metrics=["accuracy"],
    )

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        verbose=0,
    )

    for epoch in [1, 15, 30, 45, 60]:
        if epoch <= epochs:
            idx = epoch - 1
            print(
                f"Epoch {epoch:2d}/{epochs} | "
                f"Train Loss: {history.history['loss'][idx]:.4f} | "
                f"Val Loss: {history.history['val_loss'][idx]:.4f} | "
                f"Val Acc: {history.history['val_accuracy'][idx]:.2%}"
            )

    return model


def evaluate_and_predict(
    model: tf.keras.Model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    scaler: StandardScaler,
    feature_names: list[str],
) -> None:
    """Evaluate on unseen test data and predict on sample new records."""
    test_logits = model.predict(X_test, verbose=0)
    test_probs = tf.sigmoid(test_logits).numpy()
    test_preds = (test_probs >= 0.5).astype(np.float32)
    test_acc = float(np.mean(test_preds == y_test))
    print(f"\nHeld-out Test Accuracy: {test_acc:.2%}")

    # Predict on 3 new sample records (raw unscaled feature values)
    new_samples_raw = np.array(
        [
            [12.5, 18.0, 80.0, 480.0, 0.095],
            [19.8, 23.5, 130.0, 1200.0, 0.115],
            [14.0, 16.5, 90.0, 600.0, 0.098],
        ],
        dtype=np.float32,
    )
    new_samples_scaled = scaler.transform(new_samples_raw).astype(np.float32)
    sample_probs = tf.sigmoid(model.predict(new_samples_scaled, verbose=0)).numpy().ravel()

    print("\n--- Predictions on New Sample Records ---")
    for i, (raw_row, prob) in enumerate(zip(new_samples_raw, sample_probs), start=1):
        label_name = "Benign (1)" if prob >= 0.5 else "Malignant (0)"
        details = ", ".join(f"{k}={v}" for k, v in zip(feature_names, raw_row))
        print(f"Sample {i}: p(Benign)={prob:.4f} -> {label_name} | [{details}]")


def main() -> None:
    set_seed(42)
    gpus = tf.config.list_physical_devices("GPU")
    print(f"TensorFlow version: {tf.__version__} | GPUs: {len(gpus)}\n")

    X_train, y_train, X_val, y_val, X_test, y_test, scaler, feature_names = prepare_data(seed=42)
    model = build_shallow_net(input_dim=X_train.shape[1], hidden_dim=16)

    print("\n--- Training TensorFlow/Keras Model ---")
    train_model(
        model=model,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        epochs=60,
        batch_size=32,
        lr=0.01,
    )

    evaluate_and_predict(
        model=model,
        X_test=X_test,
        y_test=y_test,
        scaler=scaler,
        feature_names=feature_names,
    )


if __name__ == "__main__":
    main()


# Actual Output (captured by running this script: TensorFlow 2.21.0, CPU, Windows):
# TensorFlow version: 2.21.0 | GPUs: 0
#
# Initial shape: (569, 6) | Missing values before cleaning:
# mean radius     4
# mean texture    4
# dtype: int64
# Split shapes -> Train: (341, 5), Val: (114, 5), Test: (114, 5)
#
# --- Training TensorFlow/Keras Model ---
# Epoch  1/60 | Train Loss: 0.5502 | Val Loss: 0.3942 | Val Acc: 87.72%
# Epoch 15/60 | Train Loss: 0.1211 | Val Loss: 0.1127 | Val Acc: 95.61%
# Epoch 30/60 | Train Loss: 0.1157 | Val Loss: 0.1110 | Val Acc: 95.61%
# Epoch 45/60 | Train Loss: 0.1136 | Val Loss: 0.1131 | Val Acc: 95.61%
# Epoch 60/60 | Train Loss: 0.1119 | Val Loss: 0.1171 | Val Acc: 95.61%
#
# Held-out Test Accuracy: 86.84%
#
# --- Predictions on New Sample Records ---
# Sample 1: p(Benign)=0.9810 -> Benign (1) | [mean radius=12.5, mean texture=18.0, mean perimeter=80.0, mean area=480.0, mean smoothness=0.0949999988079071]
# Sample 2: p(Benign)=0.0000 -> Malignant (0) | [mean radius=19.799999237060547, mean texture=23.5, mean perimeter=130.0, mean area=1200.0, mean smoothness=0.11500000208616257]
# Sample 3: p(Benign)=0.9598 -> Benign (1) | [mean radius=14.0, mean texture=16.5, mean perimeter=90.0, mean area=600.0, mean smoothness=0.09799999743700027]
