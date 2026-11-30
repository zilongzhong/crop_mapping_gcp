"""Export a trained Keras model as an Earth Engine-compatible SavedModel for Vertex AI.

Earth Engine's default payload for TensorFlow models (SERIALIZED_TF_TENSORS) sends one
string per band, keyed by band name: base64 (TF web-safe alphabet) of a serialized
float32 tensor. This follows the DeSerializeInput / ReSerializeOutput pattern from
Google's "Earth Engine + Vertex AI" FCNN example, plus two additions:
  - each band tensor may be [H, W] or [H, W, 1]; bands are stacked in training order,
  - H and W are padded (symmetric) up to a multiple of 2**depth and cropped back, so the
    U-Net accepts any tile size Earth Engine sends.
Output per instance: base64 of a serialized float32 [H, W, n_classes] probability tensor.

Usage (in the training image, which has TF 2.15):
  python -m models.export --model artifacts/runs/<RUN>/unet/best.keras --out artifacts/export/unet/0.1.0
"""
import argparse
import json
from pathlib import Path

import tensorflow as tf

from etl.config import DEFAULT_CONFIG, feature_names, load_config


class DeserializeBands(tf.keras.layers.Layer):
    def __init__(self, bands, **kwargs):
        super().__init__(**kwargs)
        self.bands = list(bands)

    def call(self, inputs):
        def parse(s):
            t = tf.io.parse_tensor(s, tf.float32)
            return tf.reshape(t, tf.shape(t)[:2])               # [H, W] or [H, W, 1] -> [H, W]

        per_band = [tf.map_fn(parse, tf.io.decode_base64(inputs[b]),
                              fn_output_signature=tf.TensorSpec([None, None], tf.float32))
                    for b in self.bands]
        return tf.stack(per_band, axis=-1)                       # [B, H, W, C]

    def get_config(self):
        return {**super().get_config(), "bands": self.bands}


class PadCrop(tf.keras.layers.Layer):
    """Run `net` on input padded to a multiple of `multiple`, then crop back."""

    def __init__(self, net, multiple, **kwargs):
        super().__init__(**kwargs)
        self.net = net
        self.multiple = multiple

    def call(self, x):
        h, w = tf.shape(x)[1], tf.shape(x)[2]
        ph, pw = (-h) % self.multiple, (-w) % self.multiple
        xp = tf.pad(x, [[0, 0], [0, ph], [0, pw], [0, 0]], mode="SYMMETRIC")
        return self.net(xp, training=False)[:, :h, :w, :]


class SerializeOutput(tf.keras.layers.Layer):
    def call(self, y):
        return tf.map_fn(lambda t: tf.io.encode_base64(tf.io.serialize_tensor(t)), y,
                         fn_output_signature=tf.string)


def ee_model(net, bands, multiple):
    inputs = {b: tf.keras.Input(shape=[], dtype=tf.string, name=b) for b in bands}
    x = DeserializeBands(bands, name="deserialize")(inputs)
    y = PadCrop(net, multiple, name="unet")(x)
    out = SerializeOutput(name="probs")(y)
    return tf.keras.Model(inputs, out, name="ee_" + net.name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--model", required=True, help="trained best.keras")
    ap.add_argument("--out", required=True, help="export dir (gets saved_model.pb at its root)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    bands = feature_names(cfg["data"])
    net = tf.keras.models.load_model(args.model, compile=False)
    model = ee_model(net, bands, 2 ** cfg["model"]["depth"])
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty; model versions are immutable, bump the version")
    model.save(str(out), save_format="tf", include_optimizer=False)
    (out.parent / f"{out.name}.json").write_text(json.dumps({
        "source_model": args.model, "bands": bands, "classes": cfg["data"]["classes"],
        "input": "per band: base64 (web-safe) serialized float32 [H, W], raw export scale (x1e4)",
        "output": "per instance: base64 serialized float32 [H, W, n_classes] softmax probabilities",
        "pad_multiple": 2 ** cfg["model"]["depth"]}, indent=2) + "\n")
    print(f"exported {net.name} ({net.count_params()} params) -> {out}")


if __name__ == "__main__":
    main()
