"""TensorFlow MLP definitions."""

from __future__ import annotations

import numpy as np
import tensorflow as tf


class MLP(tf.keras.Model):
    """Fully connected network with Glorot-normal initialization."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: int,
        hidden_layers: int,
        activation: str = "tanh",
        output_bias: bool = False,
        dtype: str = "float32",
        seed: int | None = None,
        input_lower_bound: list[float] | None = None,
        input_upper_bound: list[float] | None = None,
    ) -> None:
        super().__init__(dtype=dtype)
        if hidden_layers < 1:
            raise ValueError("hidden_layers must be at least 1.")
        self.input_lower_bound = (
            tf.constant(input_lower_bound, dtype=dtype) if input_lower_bound is not None else None
        )
        self.input_upper_bound = (
            tf.constant(input_upper_bound, dtype=dtype) if input_upper_bound is not None else None
        )

        self.hidden = [
            tf.keras.layers.Dense(
                hidden_dim,
                activation=activation,
                kernel_initializer=tf.keras.initializers.GlorotNormal(
                    seed=None if seed is None else seed + index
                ),
                bias_initializer="zeros",
                dtype=dtype,
            )
            for index in range(hidden_layers)
        ]
        self.output_layer = tf.keras.layers.Dense(
            out_dim,
            activation=None,
            use_bias=output_bias,
            kernel_initializer=tf.keras.initializers.GlorotNormal(
                seed=None if seed is None else seed + hidden_layers
            ),
            bias_initializer="zeros",
            dtype=dtype,
        )

    def call(self, inputs, training: bool = False):
        x = tf.convert_to_tensor(inputs, dtype=self.dtype)
        if self.input_lower_bound is not None and self.input_upper_bound is not None:
            x = 2.0 * (x - self.input_lower_bound) / (self.input_upper_bound - self.input_lower_bound) - 1.0
        for layer in self.hidden:
            x = layer(x, training=training)
        return self.output_layer(x, training=training)


def build_mlp_from_config(config: dict) -> MLP:
    model_cfg = config.get("model", {})
    return MLP(
        in_dim=int(model_cfg.get("in_dim", 1)),
        out_dim=int(model_cfg.get("out_dim", 1)),
        hidden_dim=int(model_cfg.get("hidden_dim", 50)),
        hidden_layers=int(model_cfg.get("hidden_layers", 3)),
        activation=str(model_cfg.get("activation", "tanh")),
        output_bias=bool(model_cfg.get("output_bias", False)),
        dtype=str(model_cfg.get("dtype", "float32")),
        seed=model_cfg.get("seed"),
        input_lower_bound=model_cfg.get("input_lower_bound"),
        input_upper_bound=model_cfg.get("input_upper_bound"),
    )


class ManualMLP(tf.Module):
    """Fully connected network with explicit weights and biases."""

    def __init__(
        self,
        layers: list[int],
        dtype: str = "float32",
        input_lower_bound: list[float] | None = None,
        input_upper_bound: list[float] | None = None,
        output_bias: bool = True,
        name: str | None = None,
    ) -> None:
        super().__init__(name=name)
        if len(layers) < 2:
            raise ValueError("layers must contain at least input and output dimensions.")
        self.dtype = tf.dtypes.as_dtype(dtype)
        self.input_lower_bound = (
            tf.constant(input_lower_bound, dtype=self.dtype) if input_lower_bound is not None else None
        )
        self.input_upper_bound = (
            tf.constant(input_upper_bound, dtype=self.dtype) if input_upper_bound is not None else None
        )
        self.output_bias = output_bias
        self.weights: list[tf.Variable] = []
        self.biases: list[tf.Variable] = []

        for index, (fan_in, fan_out) in enumerate(zip(layers[:-1], layers[1:])):
            stddev = np.sqrt(2.0 / float(fan_in + fan_out))
            weight = tf.Variable(
                tf.random.truncated_normal([fan_in, fan_out], stddev=stddev, dtype=self.dtype),
                trainable=True,
                name=f"W_{index}",
            )
            bias = tf.Variable(
                tf.zeros([1, fan_out], dtype=self.dtype),
                trainable=True,
                name=f"b_{index}",
            )
            self.weights.append(weight)
            self.biases.append(bias)

    @property
    def trainable_variables(self) -> list[tf.Variable]:
        variables: list[tf.Variable] = []
        for weight, bias in zip(self.weights, self.biases):
            variables.append(weight)
            variables.append(bias)
        return variables

    def __call__(self, inputs, training: bool = False):
        del training
        x = tf.convert_to_tensor(inputs, dtype=self.dtype)
        if self.input_lower_bound is not None and self.input_upper_bound is not None:
            x = 2.0 * (x - self.input_lower_bound) / (self.input_upper_bound - self.input_lower_bound) - 1.0
        hidden = x
        for weight, bias in zip(self.weights[:-1], self.biases[:-1]):
            hidden = tf.tanh(tf.matmul(hidden, weight) + bias)
        return tf.matmul(hidden, self.weights[-1]) + self.biases[-1]


def build_manual_mlp_from_config(config: dict) -> ManualMLP:
    model_cfg = config.get("model", {})
    hidden_layers = int(model_cfg.get("hidden_layers", 3))
    hidden_dim = int(model_cfg.get("hidden_dim", 50))
    layers = [int(model_cfg.get("in_dim", 1))] + [hidden_dim] * hidden_layers + [int(model_cfg.get("out_dim", 1))]
    return ManualMLP(
        layers=layers,
        dtype=str(model_cfg.get("dtype", "float32")),
        input_lower_bound=model_cfg.get("input_lower_bound"),
        input_upper_bound=model_cfg.get("input_upper_bound"),
        output_bias=bool(model_cfg.get("output_bias", True)),
    )


def load_manual_mlp_weights(model: ManualMLP, path: str) -> None:
    archive = np.load(path)
    variables = model.trainable_variables
    if len(archive.files) != len(variables):
        raise ValueError("Saved weight count does not match model variable count.")
    for index, variable in enumerate(variables):
        key = f"arr_{index}"
        if key not in archive:
            raise ValueError(f"Missing weight array: {key}")
        variable.assign(archive[key])
