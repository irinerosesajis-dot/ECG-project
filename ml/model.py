"""
Tri-Input BiLSTM + FFT + RR-Interval Feature Fusion Keras Model Architecture.

Implements a multi-input Keras Functional API deep learning neural network:
- Branch 1: Bidirectional LSTM temporal processing for raw 1D ECG waveforms.
- Branch 2: Dense neural network for FFT frequency-domain magnitude spectra.
- Branch 3: Dense neural network for RR-interval (heartbeat timing) features.
- Fusion: Concatenation layer followed by dense regularization, batch normalization,
  dropout, and Softmax multi-class arrhythmia classification.
"""

from typing import Optional, Tuple
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, regularizers

from ml.config import (
    TARGET_LENGTH,
    FFT_SIZE,
    RR_FEATURE_SIZE,
    NUM_CLASSES,
    LSTM_UNITS,
    NUM_BILSTM_LAYERS,
    DENSE_UNITS,
    DROPOUT_RATE,
    LEARNING_RATE
)


def build_bilstm_fft_model(
    sequence_length: int = TARGET_LENGTH,
    fft_size: int = FFT_SIZE,
    rr_size: int = RR_FEATURE_SIZE,
    num_classes: int = NUM_CLASSES,
    lstm_units: int = LSTM_UNITS,
    dense_units: int = DENSE_UNITS,
    dropout_rate: float = DROPOUT_RATE,
    learning_rate: float = LEARNING_RATE,
    l2_reg: float = 1e-4
) -> models.Model:
    """Constructs and compiles the tri-input BiLSTM + FFT + RR-interval arrhythmia classification model."""
    regularizer = regularizers.l2(l2_reg)

    # BRANCH 1: TIME-DOMAIN ECG WAVEFORM SEQUENTIAL BRANCH (BiLSTM)
    input_time = layers.Input(
        shape=(sequence_length, 1),
        name="time_domain_ecg_input"
    )

    x_time = layers.Conv1D(
        filters=32,
        kernel_size=5,
        strides=1,
        padding="same",
        kernel_regularizer=regularizer,
        name="conv1d_temporal_features"
    )(input_time)
    x_time = layers.BatchNormalization(name="bn_conv1d")(x_time)
    x_time = layers.Activation("relu", name="relu_conv1d")(x_time)

    x_time = layers.Bidirectional(
        layers.LSTM(
            units=lstm_units,
            return_sequences=True,
            kernel_regularizer=regularizer,
            recurrent_dropout=0.0
        ),
        name="bilstm_layer_1"
    )(x_time)
    x_time = layers.Dropout(dropout_rate / 2.0, name="dropout_bilstm_1")(x_time)

    x_time = layers.Bidirectional(
        layers.LSTM(
            units=lstm_units // 2,
            return_sequences=False,
            kernel_regularizer=regularizer,
            recurrent_dropout=0.0
        ),
        name="bilstm_layer_2"
    )(x_time)

    time_representation = layers.Dense(
        units=dense_units,
        activation="relu",
        kernel_regularizer=regularizer,
        name="time_dense_representation"
    )(x_time)

    # BRANCH 2: FREQUENCY-DOMAIN FFT FEATURE BRANCH (Dense)
    input_fft = layers.Input(
        shape=(fft_size,),
        name="fft_frequency_input"
    )

    x_fft = layers.Dense(
        units=dense_units,
        activation="relu",
        kernel_regularizer=regularizer,
        name="fft_dense_1"
    )(input_fft)
    x_fft = layers.BatchNormalization(name="bn_fft_1")(x_fft)
    x_fft = layers.Dropout(dropout_rate / 2.0, name="dropout_fft_1")(x_fft)

    fft_representation = layers.Dense(
        units=dense_units // 2,
        activation="relu",
        kernel_regularizer=regularizer,
        name="fft_dense_representation"
    )(x_fft)

    # BRANCH 3: RR-INTERVAL (HEARTBEAT TIMING) FEATURE BRANCH (Dense)
    # Small branch: only 4 scalar features (prev_rr, next_rr, local_avg_rr,
    # rr_ratio), so a small capacity keeps it from being drowned out or
    # overfitting relative to the much larger time/FFT branches.
    input_rr = layers.Input(
        shape=(rr_size,),
        name="rr_interval_input"
    )

    x_rr = layers.Dense(
        units=16,
        activation="relu",
        kernel_regularizer=regularizer,
        name="rr_dense_1"
    )(input_rr)
    x_rr = layers.BatchNormalization(name="bn_rr_1")(x_rr)

    rr_representation = layers.Dense(
        units=8,
        activation="relu",
        kernel_regularizer=regularizer,
        name="rr_dense_representation"
    )(x_rr)

    # FEATURE FUSION & CLASSIFICATION HEAD
    fused_features = layers.Concatenate(
        name="feature_fusion_concat"
    )([time_representation, fft_representation, rr_representation])

    x_fusion = layers.Dense(
        units=dense_units * 2,
        activation="relu",
        kernel_regularizer=regularizer,
        name="fusion_dense_1"
    )(fused_features)
    x_fusion = layers.BatchNormalization(name="bn_fusion_1")(x_fusion)
    x_fusion = layers.Dropout(dropout_rate, name="dropout_fusion_1")(x_fusion)

    x_fusion = layers.Dense(
        units=dense_units,
        activation="relu",
        kernel_regularizer=regularizer,
        name="fusion_dense_2"
    )(x_fusion)

    output_layer = layers.Dense(
        units=num_classes,
        activation="softmax",
        name="arrhythmia_softmax_output"
    )(x_fusion)

    model = models.Model(
        inputs=[input_time, input_fft, input_rr],
        outputs=output_layer,
        name="BiLSTM_FFT_RR_Arrhythmia_Classifier"
    )

    optimizer = optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model
