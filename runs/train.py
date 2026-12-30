import json
from pathlib import Path

import torch

from models.MNIST_CNN import getCNNModel
from models.MNIST_MLP import getMLPModel
from trainers.trainCNN import trainCNN
from trainers.trainMLP import trainMLP
from utils.dataLoader import getMNISTDataset
from utils.evaluation import evaluation


def run(name):
    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Training {name} on {device}")
    train, validation, test = getMNISTDataset()
    factory, trainer = {"CNN": (getCNNModel, trainCNN), "MLP": (getMLPModel, trainMLP)}[name]
    model = factory().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    trainer(train, validation, model, torch.nn.CrossEntropyLoss(), optimizer, 10, device)
    report = evaluation(test, model, modelName=name, device=device)
    print(report.pop("FinalReport"))
    output = Path("checkpoints")
    output.mkdir(exist_ok=True)
    checkpoint = {"weights": model.cpu().state_dict(), "metrics": report}
    if name == "MLP":
        # SHAP uses a fixed sample from the training split as its reference.
        checkpoint["background"] = torch.stack([train.dataset[i][0] for i in range(64)])
    temporary = output / f"{name}.tmp"
    torch.save(checkpoint, temporary)
    temporary.replace(output / f"{name}.pt")
    print(json.dumps(report))


if __name__ == "__main__":
    run("CNN")
    run("MLP")
