"""Convert the TensorFlow/Keras z-prediction SavedModel to a self-contained torch.export model.

Requirements (not part of any pixi environment): Python with `tensorflow`
(only used to read the checkpoint) and `torch`, run from the repository root.

Usage:
    python convert_z_model.py SAVED_MODEL_DIR

The output is written next to the input with the extension replaced by `.pt2`, e.g.
trained/best_z_simple_conv_noise_4x.tf -> trained/best_z_simple_conv_noise_4x.pt2
"""
import sys
from pathlib import Path

import torch
from torch import nn

try:
    # torch.export lazily imports triton, whose bundled LLVM clashes with TensorFlow's
    # unless it is loaded first
    import triton.knobs  # noqa: F401
except ImportError:
    pass
import tensorflow as tf


class ZPredictionNet(nn.Module):
    """Small CNN for z prediction (PyTorch port of the original Keras model).

    Expects input of shape (N, 1, H, W) (raw pixel values) and returns (N, 1).
    """

    def __init__(self):
        super().__init__()
        self.input_size = 96
        self.conv1 = nn.Conv2d(1, 32, 3)
        self.conv2 = nn.Conv2d(32, 64, 3)
        self.fc1 = nn.Linear(64, 128)
        self.fc2 = nn.Linear(128, 1)

    def forward(self, x):
        x = nn.functional.leaky_relu(self.conv1(x), 0.2)
        x = nn.functional.max_pool2d(x, 2)
        x = nn.functional.leaky_relu(self.conv2(x), 0.2)
        x = x.mean(dim=(2, 3))
        x = nn.functional.leaky_relu(self.fc1(x), 0.2)
        return self.fc2(x)


def convert(saved_model_dir, output_file):
    reader = tf.train.load_checkpoint(str(Path(saved_model_dir) / "variables" / "variables"))

    def get(name):
        return torch.from_numpy(reader.get_tensor(f"{name}/.ATTRIBUTES/VARIABLE_VALUE"))

    state = {}
    # Keras conv kernels are HWIO, PyTorch uses OIHW
    for idx, name in ((0, "conv1"), (1, "conv2")):
        state[f"{name}.weight"] = get(f"layer_with_weights-{idx}/kernel").permute(3, 2, 0, 1).contiguous()
        state[f"{name}.bias"] = get(f"layer_with_weights-{idx}/bias")
    # Keras dense kernels are (in, out), PyTorch uses (out, in)
    for idx, name in ((2, "fc1"), (3, "fc2")):
        state[f"{name}.weight"] = get(f"layer_with_weights-{idx}/kernel").T.contiguous()
        state[f"{name}.bias"] = get(f"layer_with_weights-{idx}/bias")
    model = ZPredictionNet()
    model.load_state_dict(state)
    # An exported program contains the architecture, so loading needs no model class
    example = torch.zeros(2, 1, model.input_size, model.input_size)
    program = torch.export.export(model.eval(), (example,), dynamic_shapes=({0: torch.export.Dim("batch")},))
    torch.export.save(program, output_file, extra_files={"input_size": str(model.input_size)})


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    src = Path(sys.argv[1])
    dst = src.with_suffix(".pt2")
    convert(src, dst)
    print(f"Saved {dst}")
