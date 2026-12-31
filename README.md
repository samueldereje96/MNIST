# MNIST Digit Recognition

**[Try the Live Demo](https://mnist-digit-recognition.vercel.app/)**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-20232A?style=flat-square&logo=react&logoColor=61DAFB)
![Vite](https://img.shields.io/badge/Vite-646CFF?style=flat-square&logo=vite&logoColor=white)
![SHAP](https://img.shields.io/badge/SHAP-673AB7?style=flat-square)

Draw a digit and see how two PyTorch models read the same handwriting. Compare all ten softmax probabilities and see which strokes influenced each prediction.

![15-second walkthrough of the drawing canvas, disagreement samples, and dark mode](web/demo.gif)

The opening image is a handwritten **3** from the MNIST test set. The convolutional neural network (CNN) predicts **8** with 97.80% confidence. The multilayer perceptron (MLP) predicts **3** with 99.29% confidence.

Choose **Sample → Disagreements** to explore the 286 test images where these models predict different digits. The **MNIST label** above the canvas shows the dataset's answer. **Random sample** draws from the entire test set.

Start drawing to replace the sample. The label disappears and predictions update after each stroke. Use **Undo** to restore the previous drawing or sample. Dark mode switches the canvas to white ink on a black grid.

## Try a disagreement\n\n1. Open the [live demo](https://mnist-digit-recognition.vercel.app/) and choose **Sample → Disagreements**.\n2. Compare the two predicted digits with the MNIST label. Look at the probability assigned to the correct digit by each model.\n3. Draw over the sample and watch the predictions change. Select **Undo** to return to the labeled example.\n\n## Test Results

The CNN made 147 fewer errors on the 10,000-image MNIST test set. Open **Model details** using the info icon to see the metrics for the models currently loaded.

| Metric | CNN | MLP |
| --- | ---: | ---: |
| Accuracy | 98.92% | 97.39% |
| Errors | 108 | 261 |
| Macro F1 | 98.91% | 97.38% |
| Confusion matrix | ![CNN confusion matrix](cm/CNN/cm_CNN.png) | ![MLP confusion matrix](cm/MLP/cm_MLP.png) |

Each matrix row shows the actual digit and each column shows the predicted digit. The CNN read a 3 as a 5 once. The MLP made that mistake 11 times.

## Run Locally

Use Python 3.12 and Node.js 24. Run these commands from the repository root.

```sh
git clone https://github.com/samueldereje96/MNIST.git
cd MNIST
python -m venv env
```

Activate the environment with `env\Scripts\Activate.ps1` in PowerShell or `source env/bin/activate` on macOS or Linux.

Choose one [PyTorch installation](https://pytorch.org/get-started/previous-versions/) for your hardware. The training script selects CUDA when available.

```sh
# CPU
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu

# CUDA 13
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu130
```

Install the remaining dependencies, train both models, and build the web interface.

```sh
python -m pip install -r requirements.txt
python -m runs.train
npm ci --prefix web
npm run build --prefix web
python -m uvicorn app:app --port 8000
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). The first training run downloads MNIST to `data/` and saves the weights and metrics to `checkpoints/`. For subsequent sessions, run just the Uvicorn command. To retrain a single model, use `python -m runs.runCNN` or `python -m runs.runMLP`.

## Browser Build

The live demo runs both models and their explanations in the browser using ONNX Runtime Web. Drawings stay on your device. To build the same static site after training, export the checkpoints and test samples, then build the frontend in browser mode.

```sh
python -m pip install onnx==1.24.0
python -m runs.export_browser
npm run build --prefix web -- --mode browser
```

Serve `web/dist` from the root of a static site. The browser build uses the same trained weights and SHAP reference images as the local Python app.

## How the Comparison Works

- **Input.** The canvas sends only the ink. The server fits it inside a 20 × 20 box, centers its mass on a 28 × 28 grid, and applies the training normalization. MNIST samples use their original pixels.
- **CNN.** Two convolutional layers learn local shapes. Grad-CAM uses gradients from the second convolution to highlight regions that favor the predicted digit.
- **MLP.** Three hidden layers process the flattened pixels. Deep SHAP compares the drawing with 64 training images to estimate each pixel's influence on the predicted digit.

**Orange favors the predicted digit.** In the SHAP map, **blue counts against the predicted digit**. Stronger colors indicate greater influence within that map.

The maps explain the winning class scores before softmax. Each map uses its own color scale. The probabilities describe how the model distributes its confidence across digits, and handwritten inputs can differ from the test set.

Both models train for 10 epochs using Adam with a learning rate of 0.001 and batches of 64. A seeded split assigns 48,000 images to training and 12,000 to validation. Results can vary across hardware and runs.\n\nFor the implementation, start with the [CNN](models/MNIST_CNN.py), [MLP](models/MNIST_MLP.py), and [evaluation code](utils/evaluation.py). The [browser exporter](runs/export_browser.py) prepares the static demo after training.
