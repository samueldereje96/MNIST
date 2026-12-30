"""Package the trained models and their explanations for ONNX Runtime Web."""
import gzip
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from app import Predictor, normalize
from torchvision.datasets import MNIST

OUTPUT = Path("web/public")


def grad_cam(model, image):
    features = model.features(image)
    pooled = F.max_pool2d(features, 2)
    hidden = model.layer3(pooled.flatten(1)).relu()
    final = model.layer4(hidden).relu()
    logits = model.layer5(final)
    # Backpropagate the winning logit to the final convolution. Export explicit
    # operations because ONNX Runtime Web only runs forward graphs.
    gradient = model.layer5.weight[logits.argmax(1)]
    gradient = (gradient * (final > 0)) @ model.layer4.weight
    gradient = (gradient * (hidden > 0)) @ model.layer3.weight
    gradient = gradient.reshape_as(pooled)
    # Only the winning element of each pooling window receives a gradient.
    # The spatial mean used by Grad-CAM needs only the sum of those gradients.
    weights = gradient.sum((2, 3), keepdim=True) / 196
    heat = (features * weights).sum(1, keepdim=True).relu()
    return logits, F.interpolate(heat, size=(28, 28), mode="bilinear", align_corners=False)


def deep_shap(model, image, background):
    # Deep SHAP's ReLU rescale rule compares each activation with its reference.
    inputs = torch.cat([image, background]).flatten(1)
    x = inputs
    slopes = []
    for layer in (model.layer1, model.layer2, model.layer3):
        pre = layer(x)
        x = pre.relu()
        delta = pre[:1] - pre[1:]
        slope = torch.where(delta.abs() < 1e-6, (pre[1:] > 0).float(), (x[:1] - x[1:]) / delta)
        slopes.append(slope)
    logits = model.layer4(x[:1])
    gradient = model.layer4.weight[logits.argmax(1)]
    for layer, slope in zip((model.layer3, model.layer2, model.layer1), reversed(slopes)):
        gradient = (gradient * slope) @ layer.weight
    return logits, (gradient * (inputs[:1] - inputs[1:])).mean(0)


class BrowserModel(nn.Module):
    def __init__(self, predictor):
        super().__init__()
        self.cnn = predictor.cnn
        self.mlp = predictor.mlp
        self.register_buffer("background", predictor.explainer.explainer.data[0])

    def forward(self, image):
        cnn, cam = grad_cam(self.cnn, image)
        mlp, shap = deep_shap(self.mlp, image, self.background)
        return cnn, cam.flatten(), mlp, shap


def export():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    predictor = Predictor()
    samples = MNIST("data", train=False)
    model = BrowserModel(predictor).eval()
    torch.onnx.export(
        model, normalize(samples.data[18]), OUTPUT / "digits.onnx",
        input_names=["image"], output_names=["cnn", "cam", "mlp", "shap"],
        opset_version=17, dynamo=False,
    )
    metadata = {
        "metrics": predictor.metrics,
        "disagreements": predictor.disagreements(samples),
        "labels": samples.targets.tolist(),
    }
    (OUTPUT / "samples.json").write_text(json.dumps(metadata), encoding="utf-8")
    (OUTPUT / "samples.gz").write_bytes(gzip.compress(samples.data.numpy().tobytes(), mtime=0))


if __name__ == "__main__":
    export()
