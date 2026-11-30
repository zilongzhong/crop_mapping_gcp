"""U-Net and Attention U-Net (tf.keras 2.15) for per-pixel crop classes.

Input: raw feature bands (H, W, C), float32, in the export's scale (reflectance and
NDVI x 1e4). The Normalization layer (train-region mean/variance) is part of the
model, so Vertex AI / Earth Engine can send raw band values. H and W must be
multiples of 2**depth.
"""
import tensorflow as tf
from tensorflow.keras import layers


def conv_block(x, filters, dropout, name):
    for i in (1, 2):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False,
                          kernel_initializer="he_normal", name=f"{name}_conv{i}")(x)
        x = layers.BatchNormalization(name=f"{name}_bn{i}")(x)
        x = layers.Activation("relu", name=f"{name}_relu{i}")(x)
    if dropout:
        x = layers.SpatialDropout2D(dropout, name=f"{name}_drop")(x)
    return x


def attention_gate(skip, gate, inter_filters, name):
    """Additive attention gate (Oktay et al., 2018): reweights encoder skip features
    by their relevance to the decoder signal at the same resolution."""
    theta = layers.Conv2D(inter_filters, 1, name=f"{name}_theta")(skip)
    phi = layers.Conv2D(inter_filters, 1, name=f"{name}_phi")(gate)
    f = layers.Activation("relu", name=f"{name}_relu")(layers.Add(name=f"{name}_add")([theta, phi]))
    alpha = layers.Conv2D(1, 1, activation="sigmoid", name=f"{name}_psi")(f)
    return layers.Multiply(name=f"{name}_gated")([skip, alpha])


def build_unet(n_bands, n_classes, mean, variance, base_filters=32, depth=4,
               dropout=0.1, attention=False, name="unet"):
    inp = layers.Input((None, None, n_bands), name="bands")
    x = layers.Normalization(mean=mean, variance=variance, name="normalize")(inp)

    skips = []
    for i in range(depth):
        x = conv_block(x, base_filters * 2 ** i, 0, f"enc{i}")
        skips.append(x)
        x = layers.MaxPooling2D(name=f"pool{i}")(x)
    x = conv_block(x, base_filters * 2 ** depth, dropout, "bottleneck")

    for i in reversed(range(depth)):
        f = base_filters * 2 ** i
        x = layers.Conv2DTranspose(f, 2, strides=2, padding="same", name=f"up{i}")(x)
        skip = attention_gate(skips[i], x, max(f // 2, 1), f"att{i}") if attention else skips[i]
        x = layers.Concatenate(name=f"cat{i}")([x, skip])
        x = conv_block(x, f, 0, f"dec{i}")

    out = layers.Conv2D(n_classes, 1, activation="softmax", dtype="float32", name="probs")(x)
    return tf.keras.Model(inp, out, name=name)
