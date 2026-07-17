from __future__ import annotations

import tensorflow as tf
from tensorflow import keras


def capsule_squash(vectors: tf.Tensor, axis: int = -1, epsilon: float = 1e-7) -> tf.Tensor:
    squared_norm = tf.reduce_sum(tf.square(vectors), axis=axis, keepdims=True)
    scale = squared_norm / (1.0 + squared_norm)
    return scale * vectors / tf.sqrt(squared_norm + epsilon)


@keras.utils.register_keras_serializable(package="CBAMCapsNet")
class GlobalSquash(keras.layers.Layer):
    """Per-sample Frobenius normalization across all primary capsules."""

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        squared_norm = tf.reduce_sum(tf.square(inputs), axis=[1, 2], keepdims=True)
        scale = squared_norm / (1.0 + squared_norm)
        return scale * inputs / tf.sqrt(squared_norm + keras.backend.epsilon())


@keras.utils.register_keras_serializable(package="CBAMCapsNet")
class CapsuleWiseSquash(keras.layers.Layer):
    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        return capsule_squash(inputs)


@keras.utils.register_keras_serializable(package="CBAMCapsNet")
class CBAM(keras.layers.Layer):
    def __init__(self, reduction_ratio: int = 16, use_channel: bool = True, use_spatial: bool = True, **kwargs):
        super().__init__(**kwargs)
        self.reduction_ratio = reduction_ratio
        self.use_channel = use_channel
        self.use_spatial = use_spatial

    def build(self, input_shape):
        channels = int(input_shape[-1])
        hidden = max(channels // self.reduction_ratio, 1)
        self.mlp_1 = keras.layers.Dense(hidden, activation="relu", use_bias=True, name="channel_mlp_reduce")
        self.mlp_2 = keras.layers.Dense(channels, use_bias=True, name="channel_mlp_expand")
        self.spatial_conv = keras.layers.Conv2D(1, kernel_size=7, padding="same", activation=None, name="spatial_conv")
        super().build(input_shape)

    def call(self, inputs: tf.Tensor):
        batch = tf.shape(inputs)[0]
        channels = tf.shape(inputs)[-1]
        if self.use_channel:
            avg = tf.reduce_mean(inputs, axis=[1, 2])
            maximum = tf.reduce_max(inputs, axis=[1, 2])
            channel = tf.nn.sigmoid(self.mlp_2(self.mlp_1(avg)) + self.mlp_2(self.mlp_1(maximum)))
            channel_map = tf.reshape(channel, [batch, 1, 1, channels])
            x = inputs * channel_map
        else:
            channel_map = tf.ones([batch, 1, 1, channels], dtype=inputs.dtype)
            x = inputs

        if self.use_spatial:
            avg_spatial = tf.reduce_mean(x, axis=-1, keepdims=True)
            max_spatial = tf.reduce_max(x, axis=-1, keepdims=True)
            spatial_map = tf.nn.sigmoid(self.spatial_conv(tf.concat([avg_spatial, max_spatial], axis=-1)))
            x = x * spatial_map
        else:
            spatial_map = tf.ones_like(x[..., :1])
        return x, channel_map, spatial_map

    def get_config(self):
        config = super().get_config()
        config.update({
            "reduction_ratio": self.reduction_ratio,
            "use_channel": self.use_channel,
            "use_spatial": self.use_spatial,
        })
        return config


@keras.utils.register_keras_serializable(package="CBAMCapsNet")
class PrimaryCapsules(keras.layers.Layer):
    def __init__(self, capsule_dim: int = 8, capsule_types: int = 32, kernel_size: int = 3, **kwargs):
        super().__init__(**kwargs)
        self.capsule_dim = capsule_dim
        self.capsule_types = capsule_types
        self.kernel_size = kernel_size
        self.conv = keras.layers.Conv2D(
            filters=capsule_dim * capsule_types,
            kernel_size=kernel_size,
            strides=1,
            padding="valid",
            activation=None,
            name="primary_caps_conv",
        )

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        x = self.conv(inputs)
        shape = tf.shape(x)
        return tf.reshape(x, [shape[0], shape[1] * shape[2] * self.capsule_types, self.capsule_dim])

    def get_config(self):
        config = super().get_config()
        config.update({
            "capsule_dim": self.capsule_dim,
            "capsule_types": self.capsule_types,
            "kernel_size": self.kernel_size,
        })
        return config


@keras.utils.register_keras_serializable(package="CBAMCapsNet")
class DynamicRoutingCapsules(keras.layers.Layer):
    def __init__(self, num_capsules: int, capsule_dim: int = 16, routing_iterations: int = 3, **kwargs):
        super().__init__(**kwargs)
        self.num_capsules = num_capsules
        self.capsule_dim = capsule_dim
        self.routing_iterations = routing_iterations

    def build(self, input_shape):
        input_capsules = int(input_shape[1])
        input_dim = int(input_shape[2])
        self.transform = self.add_weight(
            name="transform",
            shape=(input_capsules, self.num_capsules, self.capsule_dim, input_dim),
            initializer="glorot_uniform",
            trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        # u_hat: [batch, input_capsules, output_capsules, output_dim]
        u_hat = tf.einsum("bni,nkdi->bnkd", inputs, self.transform)
        logits = tf.zeros(tf.shape(u_hat)[:3], dtype=inputs.dtype)
        output = None
        for iteration in range(self.routing_iterations):
            coupling = tf.nn.softmax(logits, axis=-1)
            preactivation = tf.reduce_sum(coupling[..., None] * u_hat, axis=1)
            output = capsule_squash(preactivation)
            if iteration < self.routing_iterations - 1:
                agreement = tf.reduce_sum(u_hat * output[:, None, :, :], axis=-1)
                logits = logits + agreement
        return output

    def get_config(self):
        config = super().get_config()
        config.update({
            "num_capsules": self.num_capsules,
            "capsule_dim": self.capsule_dim,
            "routing_iterations": self.routing_iterations,
        })
        return config


@keras.utils.register_keras_serializable(package="CBAMCapsNet")
class CapsuleLength(keras.layers.Layer):
    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        return tf.sqrt(tf.reduce_sum(tf.square(inputs), axis=-1) + keras.backend.epsilon())
