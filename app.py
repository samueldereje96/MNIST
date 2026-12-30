import base64
import binascii
import random
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from threading import Lock

import numpy as np
import shap
import torch
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field
from torch.nn import functional as F
from torchvision.datasets import MNIST

from models.MNIST_CNN import getCNNModel
from models.MNIST_MLP import getMLPModel

ROOT = Path(__file__).resolve().parent


def preprocess(png):
    """Fit the ink into a 20px box and center its mass on the MNIST grid."""
    try:
        with Image.open(BytesIO(base64.b64decode(png, validate=True)), formats=["PNG"]) as image:
            if image.size != (280, 280) or image.mode != "RGBA":
                raise ValueError
            ink = image.getchannel("A")
    except (ValueError, binascii.Error, OSError, Image.DecompressionBombError):
        raise HTTPException(422, "Expected a 280 × 280 drawing.")
    box = ink.getbbox()
    if not box:
        raise HTTPException(422, "Draw a digit first.")
    ink = ink.crop(box)
    scale = 20 / max(ink.size)
    size = tuple(max(1, round(length * scale)) for length in ink.size)
    ink = ink.resize(size, Image.Resampling.LANCZOS)
    pixels = np.asarray(ink, dtype=float)
    rows, cols = np.indices(pixels.shape)
    x = round(13.5 - (pixels * cols).sum() / pixels.sum())
    y = round(13.5 - (pixels * rows).sum() / pixels.sum())
    centered = Image.new("L", (28, 28))
    centered.paste(ink, (x, y))
    return torch.tensor(np.asarray(centered))


def normalize(pixels):
    return (pixels.float().reshape(-1, 1, 28, 28) / 255 - 0.1307) / 0.3081


def grad_cam(model, image):
    features = model.features(image)
    scores = model.classify(features)
    gradient = torch.autograd.grad(scores.max(), features)[0]
    weights = gradient.mean(dim=(2, 3), keepdim=True)
    heat = (weights * features).sum(dim=1, keepdim=True).relu()
    return F.interpolate(heat, size=(28, 28), mode="bilinear", align_corners=False)


def result(scores, heat):
    values = heat.detach().flatten()
    maximum = values.abs().max()
    return {
        "probabilities": scores.double().softmax(dim=1).flatten().tolist(),
        "heat": (values / maximum if maximum else values).tolist(),
    }


class Predictor:
    def __init__(self):
        torch.set_num_threads(2)
        self.cnn, cnn_checkpoint = self.load("CNN", getCNNModel())
        self.mlp, mlp_checkpoint = self.load("MLP", getMLPModel())
        self.metrics = {"CNN": cnn_checkpoint["metrics"], "MLP": mlp_checkpoint["metrics"]}
        self.explainer = shap.DeepExplainer(self.mlp, mlp_checkpoint["background"])
        # DeepExplainer temporarily installs hooks on the shared MLP.
        self.lock = Lock()

    @staticmethod
    def load(name, model):
        path = ROOT / "checkpoints" / f"{name}.pt"
        if not path.exists():
            raise FileNotFoundError(f"Missing {path.name}. Run python -m runs.train first.")
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["weights"])
        return model.eval(), checkpoint

    @torch.inference_mode()
    def disagreements(self, samples):
        # Only the selected sample needs heatmaps.
        matches = []
        for batch in samples.data.split(512):
            images = normalize(batch)
            matches.append(self.cnn(images).argmax(1) != self.mlp(images).argmax(1))
        return torch.cat(matches).nonzero().flatten().tolist()

    def predict(self, pixels):
        image = normalize(pixels)
        with self.lock:
            with torch.no_grad():
                cnn_scores, mlp_scores = self.cnn(image), self.mlp(image)
            cnn_heat = grad_cam(self.cnn, image)
            # For ranked outputs, SHAP's default check assumes all ten classes.
            values, classes = self.explainer.shap_values(image, ranked_outputs=1, check_additivity=False)
            digit = classes.item()
            if digit != mlp_scores.argmax().item():
                raise RuntimeError("SHAP target differs from the predicted digit.")
            expected = self.explainer.expected_value[digit]
            if not np.isclose(values.sum() + expected, mlp_scores[0, digit].item(), atol=0.01):
                raise RuntimeError("SHAP values do not account for the predicted score.")
            return {
                "pixels": pixels.flatten().tolist(),
                "CNN": result(cnn_scores, cnn_heat),
                "MLP": result(mlp_scores, torch.from_numpy(values)),
            }


@asynccontextmanager
async def lifespan(app):
    app.state.predictor = Predictor()
    app.state.samples = MNIST(ROOT / "data", train=False)
    app.state.disagreements = app.state.predictor.disagreements(app.state.samples)
    yield


app = FastAPI(lifespan=lifespan)


class Drawing(BaseModel):
    png: str = Field(max_length=450000)


@app.post("/api/predict")
def predict(drawing: Drawing):
    return app.state.predictor.predict(preprocess(drawing.png))


@app.get("/api/sample/disagreement")
def disagreement(exclude: int | None = None):
    indices = app.state.disagreements
    if not indices:
        raise HTTPException(404, "Both models agree on every test image.")
    choices = [index for index in indices if index != exclude]
    return sample(random.choice(choices or indices))


@app.get("/api/sample/{index}")
def sample(index: int):
    samples = app.state.samples
    if not 0 <= index < len(samples):
        raise HTTPException(404, "Sample not found.")
    prediction = app.state.predictor.predict(samples.data[index])
    return {**prediction, "index": index, "label": samples.targets[index].item()}


@app.get("/api/metrics")
def metrics():
    return app.state.predictor.metrics


if (ROOT / "web/dist").is_dir():
    app.mount("/", StaticFiles(directory=ROOT / "web/dist", html=True), name="web")
