# Paddy Leaf Disease Detection

Deep learning classification and real-time webcam detection of **10 paddy (rice) leaf diseases** using PyTorch transfer learning across five CNN/vision architectures.

## Dataset Classes (10)

The training and evaluation scripts expect an `ImageFolder` dataset directory at `new_images/` containing the following 10 classes (alphabetical order):

1. `bacterial_leaf_blight`
2. `bacterial_leaf_streak`
3. `bacterial_panicle_blight`
4. `blast`
5. `brown_spot`
6. `dead_heart`
7. `downy_mildew`
8. `hispa`
9. `normal`
10. `tungro`

## Project Structure

| File | Description |
| --- | --- |
| `train.py` | Fine-tunes **MobileNetV2** (saves `best_plant_model.pth`) |
| `resnet.py` | Fine-tunes **ResNet50** (saves `best_plant_model_resnet.pth`) |
| `efficent.py` | Fine-tunes **EfficientNetV2-S** (saves `best_plant_model_efficientnet.pth`) |
| `densenet_train.py` | Fine-tunes **DenseNet121** (saves `best_plant_model_densenet.pth`) |
| `ConvNeXtTiny.py` | Fine-tunes **ConvNeXt-Tiny** (saves `best_plant_model_convnext.pth`) |
| `evaluate_models.py` | Evaluates saved models on the validation split and generates confusion matrices |
| `live_camera.py` | Real-time webcam disease detection using OpenCV and a trained `.pth` model |
| `confusion_matrix_*.png` | Generated confusion matrix plots for each architecture |

## Setup

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux / macOS
# source venv/bin/activate

pip install -r requirements.txt
```

## Usage

### 1. Train a Model
Place your dataset under `new_images/<class_name>/` and run any training script:

```bash
python train.py
python resnet.py
python efficent.py
python densenet_train.py
python ConvNeXtTiny.py
```

### 2. Evaluate Saved Models
```bash
python evaluate_models.py
```

### 3. Live Webcam Inference
Update `MODEL_TYPE`, `WEIGHTS_PATH`, and `CLASS_NAMES` in `live_camera.py`, then run:

```bash
python live_camera.py
```
Press `q` to quit the live preview window.

## Confusion Matrices

- `confusion_matrix_mobilenetv2.png`
- `confusion_matrix_resnet50.png`
- `confusion_matrix_efficientnetv2.png`
- `confusion_matrix_densenet121.png`
- `confusion_matrix_convnext.png`
