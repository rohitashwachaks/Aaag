"""
LSTM-based sequence forecaster for volcanic activity.

Architecture:
  - Stacked LSTM layers with dropout regularisation
  - Multi-step input window → single-day probability output
  - Optional attention mechanism for interpretability
  - Outputs: eruption probability (0–1) + activity score
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

MODEL_DIR = Path(__file__).parents[2] / "data" / "processed"
MODEL_DIR.mkdir(parents=True, exist_ok=True)


class LSTMForecaster:
    """
    LSTM neural network for multi-feature volcanic activity forecasting.

    Input : (batch, seq_len, n_features) — 30-day lookback window
    Output: eruption probability in [0, 1]
    """

    FEATURE_COLS = [
        "eq_count", "eq_mag_max", "eq_energy_j",
        "tilt_mean_urad", "tilt_velocity", "tilt_acceleration",
        "so2_flux_td", "so2_velocity",
        "gps_up_mm", "gps_up_velocity",
        "composite_anomaly",
        "eq_count_roll7d", "eq_energy_roll7d",
        "tilt_roll7d", "so2_roll7d",
        "day_sin", "day_cos",
    ]

    def __init__(
        self,
        seq_len: int = 30,
        hidden_units: list[int] = None,
        dropout_rate: float = 0.2,
        learning_rate: float = 0.001,
        epochs: int = 100,
        batch_size: int = 32,
    ):
        self.seq_len = seq_len
        self.hidden_units = hidden_units or [64, 32]
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.model = None
        self.feature_cols: list[str] = []
        self.history = None

    # ------------------------------------------------------------------
    # Build model
    # ------------------------------------------------------------------

    def _build_model(self, n_features: int):
        try:
            import tensorflow as tf
            from tensorflow import keras
        except ImportError:
            raise ImportError("TensorFlow not installed. Run: pip install tensorflow")

        tf.random.set_seed(42)

        inputs = keras.Input(shape=(self.seq_len, n_features), name="timeseries_input")

        x = inputs
        for i, units in enumerate(self.hidden_units):
            return_seq = i < len(self.hidden_units) - 1
            x = keras.layers.LSTM(
                units,
                return_sequences=return_seq,
                name=f"lstm_{i+1}",
                kernel_regularizer=keras.regularizers.l2(1e-4),
            )(x)
            x = keras.layers.Dropout(self.dropout_rate, name=f"dropout_{i+1}")(x)
            x = keras.layers.LayerNormalization(name=f"layernorm_{i+1}")(x) if return_seq else x

        # Fully connected head
        x = keras.layers.Dense(16, activation="relu", name="dense_1")(x)
        x = keras.layers.Dropout(self.dropout_rate / 2)(x)
        output = keras.layers.Dense(1, activation="sigmoid", name="eruption_prob")(x)

        model = keras.Model(inputs=inputs, outputs=output)
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss="binary_crossentropy",
            metrics=["accuracy", keras.metrics.AUC(name="auc")],
        )
        return model

    # ------------------------------------------------------------------
    # Fit
    # ------------------------------------------------------------------

    def fit(
        self,
        df: pd.DataFrame,
        target_col: str = "eruption_label",
        feature_cols: Optional[list[str]] = None,
        validation_split: float = 0.15,
        early_stopping_patience: int = 15,
    ) -> "LSTMForecaster":
        try:
            import tensorflow as tf
            from tensorflow import keras
        except ImportError:
            raise ImportError("TensorFlow not installed.")

        available = [c for c in (feature_cols or self.FEATURE_COLS) if c in df.columns]
        if not available:
            raise ValueError("No feature columns found in DataFrame")

        self.feature_cols = available
        logger.info("LSTM features: %d columns, seq_len=%d", len(available), self.seq_len)

        # Binarise target: 1 = precursor or erupting
        y_raw = (df[target_col].values >= 1).astype(float)

        X, y = self._make_sequences(df[available].values, y_raw, self.seq_len)

        # Class weighting for imbalanced labels
        pos_rate = y.mean()
        neg_rate = 1 - pos_rate
        class_weight = {0: pos_rate * 10, 1: neg_rate * 10} if pos_rate > 0 else None
        logger.info("Class balance: %.1f%% eruption/precursor", pos_rate * 100)

        self.model = self._build_model(len(available))

        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor="val_auc",
                patience=early_stopping_patience,
                mode="max",
                restore_best_weights=True,
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=7,
                min_lr=1e-6,
            ),
        ]

        logger.info("Training LSTM for up to %d epochs…", self.epochs)
        self.history = self.model.fit(
            X, y,
            epochs=self.epochs,
            batch_size=self.batch_size,
            validation_split=validation_split,
            callbacks=callbacks,
            class_weight=class_weight,
            verbose=0,
        )
        best_auc = max(self.history.history.get("val_auc", [0]))
        logger.info("LSTM training complete — best val AUC=%.4f", best_auc)
        return self

    # ------------------------------------------------------------------
    # Predict / Forecast
    # ------------------------------------------------------------------

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Return eruption probability for each day from seq_len onward."""
        if self.model is None:
            raise RuntimeError("Model not fitted.")
        available = [c for c in self.feature_cols if c in df.columns]
        X, _ = self._make_sequences(df[available].values, np.zeros(len(df)), self.seq_len)
        return self.model.predict(X, verbose=0).flatten()

    def forecast(
        self,
        df: pd.DataFrame,
        steps: int = 7,
        mc_samples: int = 50,
    ) -> pd.DataFrame:
        """
        Monte Carlo Dropout forecast for `steps` days.
        Returns probability estimate with uncertainty intervals.
        """
        if self.model is None:
            raise RuntimeError("Model not fitted.")

        try:
            import tensorflow as tf
        except ImportError:
            raise ImportError("TensorFlow not installed.")

        available = [c for c in self.feature_cols if c in df.columns]
        arr = df[available].values
        last_date = pd.to_datetime(df["date"].iloc[-1], utc=True)

        results = []
        for step in range(steps):
            window = arr[-(self.seq_len) :]
            X = window[np.newaxis, :, :]  # (1, seq_len, features)

            # Monte Carlo dropout: run model N times in training mode
            preds = []
            for _ in range(mc_samples):
                p = self.model(X, training=True).numpy().flatten()[0]
                preds.append(p)
            preds = np.array(preds)

            pred_date = last_date + pd.Timedelta(days=step + 1)
            results.append(
                {
                    "date": pred_date,
                    "forecast": float(np.mean(preds)),
                    "lower_ci": float(np.percentile(preds, 5)),
                    "upper_ci": float(np.percentile(preds, 95)),
                    "std": float(np.std(preds)),
                    "model": "LSTM",
                }
            )

            # Append predicted row to array (using mean of last row + noise)
            # for next-step prediction
            next_row = arr[-1:] + np.random.normal(0, 0.05, (1, arr.shape[1]))
            arr = np.vstack([arr[1:], next_row])

        return pd.DataFrame(results)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _make_sequences(X: np.ndarray, y: np.ndarray, seq_len: int):
        X_seq, y_seq = [], []
        for i in range(seq_len, len(X)):
            X_seq.append(X[i - seq_len : i])
            y_seq.append(y[i])
        return np.array(X_seq, dtype=np.float32), np.array(y_seq, dtype=np.float32)

    def get_training_history(self) -> pd.DataFrame:
        if self.history is None:
            return pd.DataFrame()
        return pd.DataFrame(self.history.history)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: Optional[Path] = None):
        if self.model is None:
            raise RuntimeError("No model to save.")
        weights_path = path or (MODEL_DIR / "lstm_weights.h5")
        meta_path = MODEL_DIR / "lstm_meta.pkl"
        self.model.save_weights(str(weights_path))
        import joblib
        joblib.dump(
            {
                "feature_cols": self.feature_cols,
                "seq_len": self.seq_len,
                "hidden_units": self.hidden_units,
                "dropout_rate": self.dropout_rate,
                "learning_rate": self.learning_rate,
            },
            meta_path,
        )
        logger.info("LSTM saved → %s", weights_path)

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "LSTMForecaster":
        import joblib
        meta_path = MODEL_DIR / "lstm_meta.pkl"
        weights_path = path or (MODEL_DIR / "lstm_weights.h5")
        meta = joblib.load(meta_path)
        obj = cls(
            seq_len=meta["seq_len"],
            hidden_units=meta["hidden_units"],
            dropout_rate=meta["dropout_rate"],
            learning_rate=meta["learning_rate"],
        )
        obj.feature_cols = meta["feature_cols"]
        obj.model = obj._build_model(len(meta["feature_cols"]))
        obj.model.load_weights(str(weights_path))
        return obj
