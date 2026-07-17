from __future__ import annotations

from dataclasses import dataclass

from tensorflow import keras

from .layers import (
    CBAM,
    CapsuleLength,
    CapsuleWiseSquash,
    DynamicRoutingCapsules,
    GlobalSquash,
    PrimaryCapsules,
)


@dataclass(frozen=True)
class Variant:
    attention: bool
    channel_attention: bool
    spatial_attention: bool
    capsules: bool
    global_squash: bool


VARIANTS = {
    "cnn": Variant(False, False, False, False, False),
    "cbam_cnn": Variant(True, True, True, False, False),
    "capsnet": Variant(False, False, False, True, False),
    "ca_capsnet": Variant(True, True, False, True, True),
    "sa_capsnet": Variant(True, False, True, True, True),
    "cbam_capsnet_conventional": Variant(True, True, True, True, False),
    "cbam_capsnet_global": Variant(True, True, True, True, True),
}


def build_model(
    num_classes: int,
    variant: str = "cbam_capsnet_global",
    input_shape: tuple[int, int, int] = (8, 9, 4),
    reduction_ratio: int = 16,
    routing_iterations: int = 3,
    learning_rate: float = 1e-4,
):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; choose from {sorted(VARIANTS)}")
    spec = VARIANTS[variant]
    inputs = keras.Input(shape=input_shape, name="eeg_input")
    x = keras.layers.Conv2D(64, 5, padding="same", activation="relu", name="conv1")(inputs)
    x = keras.layers.Conv2D(128, 4, padding="same", activation="relu", name="conv2")(x)
    x = keras.layers.Conv2D(256, 4, padding="same", activation="relu", name="conv3")(x)

    if spec.attention:
        x, channel_map, spatial_map = CBAM(
            reduction_ratio=reduction_ratio,
            use_channel=spec.channel_attention,
            use_spatial=spec.spatial_attention,
            name="cbam",
        )(x)
    else:
        # Named identity outputs make downstream tooling consistent.
        channel_map = keras.layers.Lambda(lambda z: z[:, :1, :1, :], name="identity_channel_map")(x)
        spatial_map = keras.layers.Lambda(lambda z: z[..., :1] * 0.0 + 1.0, name="identity_spatial_map")(x)

    if spec.capsules:
        primary = PrimaryCapsules(name="primary_capsules")(x)
        primary = (GlobalSquash(name="global_squash") if spec.global_squash else CapsuleWiseSquash(name="capsule_squash"))(primary)
        emotion = DynamicRoutingCapsules(
            num_capsules=num_classes,
            capsule_dim=16,
            routing_iterations=routing_iterations,
            name="emotion_capsules",
        )(primary)
        lengths = CapsuleLength(name="capsule_lengths")(emotion)
        outputs = keras.layers.Softmax(name="class_probabilities")(lengths)
        feature_tensor = emotion
    else:
        pooled = keras.layers.GlobalAveragePooling2D(name="global_average_pool")(x)
        dense = keras.layers.Dense(128, activation="relu", name="classifier_dense")(pooled)
        dense = keras.layers.Dropout(0.5, name="classifier_dropout")(dense)
        outputs = keras.layers.Dense(num_classes, activation="softmax", name="class_probabilities")(dense)
        feature_tensor = dense

    model = keras.Model(inputs, outputs, name=variant)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=[keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )
    attention_model = keras.Model(inputs, [channel_map, spatial_map], name=f"{variant}_attention")
    feature_model = keras.Model(inputs, feature_tensor, name=f"{variant}_features")
    return model, attention_model, feature_model
