from __future__ import annotations

import argparse

import tensorflow as tf
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

from .model import build_model


def model_flops(model: tf.keras.Model) -> int:
    concrete = tf.function(lambda x: model(x, training=False)).get_concrete_function(
        tf.TensorSpec([1, 8, 9, 4], tf.float32)
    )
    frozen = convert_variables_to_constants_v2(concrete)
    graph = frozen.graph.as_graph_def()
    with tf.Graph().as_default() as profile_graph:
        tf.graph_util.import_graph_def(graph, name="")
        options = tf.compat.v1.profiler.ProfileOptionBuilder.float_operation()
        profile = tf.compat.v1.profiler.profile(profile_graph, options=options)
    return int(profile.total_float_ops if profile is not None else 0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile CBAM-CapsNet parameters and FLOPs.")
    parser.add_argument("--num-classes", type=int, required=True)
    parser.add_argument("--variant", default="cbam_capsnet_global")
    args = parser.parse_args()

    model, _, _ = build_model(num_classes=args.num_classes, variant=args.variant)
    parameters = model.count_params()
    flops = model_flops(model)
    print(f"Variant: {args.variant}")
    print(f"Trainable and non-trainable parameters: {parameters:,}")
    print(f"Approximate FLOPs per batch-1 forward pass: {flops:,}")
    print(f"Float32 parameter storage: {parameters * 4 / (1024 ** 2):.3f} MiB")


if __name__ == "__main__":
    main()
