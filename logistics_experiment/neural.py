"""Optional TensorFlow architectures. Feature positions are not time steps."""

import numpy as np


def initialize_tensorflow(config):
    try:
        import tensorflow as tf
    except ImportError as error:
        raise RuntimeError("Training requires a compatible TensorFlow installation.") from error
    tf.keras.utils.set_random_seed(config.seed)
    if config.deterministic_tensorflow:
        tf.config.experimental.enable_op_determinism()
    return tf


def neural_predictors(tf, x, y, validation, config):
    keras = tf.keras
    layers = keras.layers
    for name, epochs in (
        ("lstm", config.lstm_epochs), ("cnn", config.cnn_epochs),
        ("cnn_bilstm", config.hybrid_epochs),
    ):
        # Legacy LSTM sees one step containing all features. The other
        # architectures treat the ordered features as positions on one axis.
        shape = (1, x.shape[1]) if name == "lstm" else (x.shape[1], 1)
        if name == "lstm":
            architecture = [layers.LSTM(config.lstm_units, activation="relu"), layers.Dropout(0.2)]
        elif name == "cnn":
            architecture = [
                layers.Conv1D(config.cnn_filters, 2, activation="relu"),
                layers.Dropout(0.2), layers.Flatten(), layers.Dense(32, activation="relu"),
            ]
        else:
            architecture = [
                layers.Conv1D(config.hybrid_filters, 2, activation="relu"),
                layers.BatchNormalization(),
                layers.Bidirectional(layers.LSTM(config.hybrid_lstm_units, activation="relu")),
                layers.Dropout(0.2), layers.Dense(64, activation="relu"), layers.Dropout(0.1),
            ]
        estimators = []
        for i in range(y.shape[1]):
            keras.utils.set_random_seed((config.seed + i) % 2**32)
            model = keras.Sequential([
                keras.Input(shape=shape),
                *(layer.__class__.from_config(layer.get_config()) for layer in architecture),
                layers.Dense(1),
            ])
            model.compile(optimizer=keras.optimizers.Adam(config.learning_rate), loss="mse")
            model.fit(
                x.reshape((-1, *shape)), y[:, i],
                validation_data=(validation[0].reshape((-1, *shape)), validation[1][:, i]),
                epochs=epochs, batch_size=config.batch_size, verbose=0,
                callbacks=[
                    keras.callbacks.EarlyStopping(
                        monitor="val_loss", patience=config.early_stopping_patience,
                        restore_best_weights=True,
                    ),
                    keras.callbacks.ReduceLROnPlateau(
                        monitor="val_loss", factor=0.5, patience=config.lr_patience,
                        min_lr=min(0.00001, config.learning_rate),
                    ),
                ],
            )
            estimators.append(model)

        def predict(features, estimators=estimators, shape=shape):
            shaped = features.reshape((-1, *shape))
            return np.column_stack([
                model.predict(shaped, batch_size=config.batch_size, verbose=0).ravel()
                for model in estimators
            ])

        yield name, predict
