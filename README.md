# 🤟 SignLearn AI
### Deep Learning-Based American Sign Language Alphabet Recognition for Interactive Learning

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://signlearn-ai.streamlit.app/)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-API-red?logo=keras&logoColor=white)](https://keras.io/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![Kaggle](https://img.shields.io/badge/Kaggle-ASL%20Alphabet-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/grassknoted/asl-alphabet)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

<div align="center">
  <img src="https://img.shields.io/badge/Test%20Accuracy-99.72%25-brightgreen" alt="Best test accuracy">
  <img src="https://img.shields.io/badge/Models-4-blue" alt="Four models">
  <img src="https://img.shields.io/badge/Classes-29-purple" alt="29 classes">
  <img src="https://img.shields.io/badge/Dataset-87%2C000%20Images-8B5CF6" alt="87,000 source images">
</div>

<div align="center">
  <h3>Small gestures, meaningful connections.</h3>
  <p>Learn · Recognize · Connect</p>
</div>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Dataset](#-dataset)
- [Data Preprocessing](#-data-preprocessing)
- [Models Architecture](#-models-architecture)
- [Performance Comparison](#-performance-comparison)
- [Detailed Per-Class Performance](#-detailed-per-class-performance)
- [Error Analysis](#-error-analysis)
- [Comprehensive Model Comparison](#-comprehensive-model-comparison)
- [Key Features](#-key-features)
- [Installation](#-installation)
- [Usage](#-usage)
- [Live Demo](#-live-demo)
- [Project Structure](#-project-structure)
- [Technologies Used](#-technologies-used)
- [Future Improvements](#-future-improvements)
- [References](#-references)
- [Contributors](#-contributors)
- [License](#-license)
- [Acknowledgments](#-acknowledgments)
- [Contact](#-contact)
- [Quick Stats](#-quick-stats)

---

## 🎯 Overview

**SignLearn AI** is an educational web application designed to support the learning of the American Sign Language (ASL) alphabet through deep learning-based image classification. It compares four neural network architectures to recognize alphabet hand gestures and three additional dataset classes.

Learning a new sign language requires repeated practice and visual feedback. This project provides a space to explore sample gestures, submit hand images, and practice alphabet recognition through an interactive quiz. It also demonstrates the trade-offs between model accuracy, computational efficiency, and model size.

### 🎓 Academic Context

- **Developer:** Nur Aini
- **Student ID (NIM):** 202410370110381
- **Course:** Machine Learning 
- **Institution:** Universitas Muhammadiyah Malang
- **Project Type:** Final Practical Examination (UAP)
- **Theme:** Education
- **Data Type:** Image

### 🌟 Project Highlights

- Four deep learning models: Custom CNN, ResNet50, MobileNetV2, and VGG16.
- Balanced dataset containing 87,000 source images across 29 classes.
- Reproducible stratified training, validation, and testing split.
- Best held-out testing accuracy of **99.72%** (ResNet50).
- Streamlit interface designed for image recognition, alphabet learning, practice quizzes, and performance analytics.
- Model training and evaluation performed locally using Python and Jupyter notebooks in Visual Studio Code.

> SignLearn AI is an educational prototype for ASL alphabet image classification, not a complete sign language interpreter. ASL is distinct from BISINDO and other sign languages.

---

## 📊 Dataset

### Dataset Information

| Attribute | Description |
|---|---|
| Dataset | ASL Alphabet |
| Source | [Kaggle — ASL Alphabet](https://www.kaggle.com/datasets/grassknoted/asl-alphabet) |
| Dataset Publisher | grassknoted (Akash) |
| Source Training Images | 87,000 |
| Total Files Identified by EDA | 87,028 image files, including the separate supplied test folder |
| Classes | 29 |
| Images per Class | 3,000 |
| Sampled Image Dimensions | 200 × 200 pixels |
| Sampled Color Format | RGB (3 channels) |
| Model Input Dimensions | 224 × 224 × 3 |
| Dataset Distribution | Balanced |

The 29 classes comprise the 26 alphabet letters A–Z and three additional labels: `del`, `nothing`, and `space`.

### Class Distribution

| Class | Training | Validation | Testing | Total |
|---|---:|---:|---:|---:|
| A–Z (each of 26 classes) | 2,400 | 300 | 300 | 3,000 |
| del | 2,400 | 300 | 300 | 3,000 |
| nothing | 2,400 | 300 | 300 | 3,000 |
| space | 2,400 | 300 | 300 | 3,000 |
| **Total (29 classes)** | **69,600** | **8,700** | **8,700** | **87,000** |

The separate 28 sample test images supplied with the original dataset are not part of the 8,700-image held-out test split used for the reported model comparison.

### 📈 Data Distribution Visualization

```text
Training     80%  ████████████████████████████████  69,600
Validation   10%  ████                               8,700
Testing      10%  ████                               8,700
```

### ⚖️ Dataset Balance

Every class contains the same number of images. Consequently, oversampling, undersampling, and class weighting are not required to correct class-frequency imbalance in this experiment.

The [EDA notebook](notebooks/01_eda.ipynb) documents class counts, class distribution plots, sample gestures, and image characteristics. A sample of 2,900 images (100 per class) was examined for image dimensions and color format.

### Example Images

The learning gallery uses representative images from the training split, generated locally by `utils/prepare_assets.py`. See the dataset page and license before redistributing these examples.

---

## ⚙️ Data Preprocessing

All models use the same split manifest and class ordering to support reproducible comparison.

```text
Kaggle ASL Alphabet Dataset (87,000 images)
    ↓
Exploratory Data Analysis
    ↓
Stratified Data Splitting (80 / 10 / 10)
    ↓
RGB Conversion and Resizing (224 × 224)
    ↓
Architecture-Specific Preprocessing
    ↓
Training / Validation / Held-out Testing
```

### Preprocessing Configuration

| Model | Input Preprocessing | Training Augmentation |
|---|---|---|
| Custom CNN | Rescale pixel values to [0, 1] | Rotation, zoom, translation, contrast |
| ResNet50 | ImageNet preprocessing: RGB to BGR and channel mean subtraction | Not applied |
| MobileNetV2 | Rescale pixel values to [-1, 1] | Not applied |
| VGG16 | ImageNet preprocessing: RGB to BGR and channel mean subtraction | Not applied |

The random seed is `42`. Horizontal flipping is not applied. Images are loaded in batches rather than holding the entire image dataset in memory.

The split and class mapping are stored in [`results/split_manifest.csv`](results/split_manifest.csv) and [`models/class_names.json`](models/class_names.json). Relative image paths allow the dataset to be retrieved on other computers with KaggleHub.

**Methodological note:** the transfer learning models use frozen feature extraction without augmentation to reduce CPU computation. The Custom CNN is trained from scratch with augmentation; therefore, the experiment compares complete training pipelines, not architecture alone.

---

## 🏗️ Models Architecture

### 1️⃣ Custom CNN (Convolutional Neural Network)

The Custom CNN serves as the baseline model and learns visual features directly from ASL training images without pretrained weights.

**Architecture Overview:**

```text
Input (224 × 224 × 3)
    ↓
RandomRotation → RandomZoom → RandomTranslation → RandomContrast
    ↓
Rescaling (1 / 255)
    ↓
Conv2D(32, stride=2, ReLU) → BatchNorm → MaxPool
    ↓
Conv2D(64, ReLU) → BatchNorm → MaxPool
    ↓
Conv2D(128, ReLU) → BatchNorm → MaxPool
    ↓
Conv2D(256, ReLU) → BatchNorm → MaxPool
    ↓
GlobalAveragePooling2D
    ↓
Dense(128, ReLU) → Dropout(0.4)
    ↓
Dense(29, Softmax)
```

**Key Features:**
- Four convolutional blocks with increasing filter counts (32 → 64 → 128 → 256).
- Batch normalization and global average pooling.
- Training-only image augmentation and dropout regularization.
- Smallest saved model and fastest measured inference among the four experiments.

**Training Configuration:**
- Optimizer: Adam (learning rate = 0.001)
- Loss: Sparse Categorical Crossentropy
- Maximum epochs: 10, with EarlyStopping (patience = 3)
- Batch size: 32
- Checkpoint criterion: validation accuracy

**Notebook:** [`03_cnn.ipynb`](notebooks/03_cnn.ipynb)

---

### 2️⃣ ResNet50 (Residual Network)

ResNet50 uses residual connections to learn deep representations. In SignLearn AI, the pretrained backbone is frozen and used to extract features once before training a custom classification head.

**Architecture Overview:**

```text
Input (224 × 224 × 3)
    ↓
ResNet50-specific preprocessing
    ↓
ResNet50 (ImageNet pretrained, frozen, include_top=False)
    ↓
GlobalAveragePooling2D → 2,048 features
    ↓
Dense(256, ReLU) → BatchNorm → Dropout(0.4)
    ↓
Dense(128, ReLU) → Dropout(0.3)
    ↓
Dense(29, Softmax)
```

**Transfer Learning Strategy:**
- Extract features from training and validation images with the frozen backbone.
- Train only the new classification head.
- Use Adam (learning rate = 0.001), up to 10 epochs, and EarlyStopping (patience = 3).
- Feature extraction batch size: 16; classifier batch size: 128.
- Merge the frozen feature extractor and trained classifier into a single `.keras` model.

**Result:** ResNet50 achieved the highest validation and testing accuracy and was selected as the default recognition model.

**Notebook:** [`04_resnet50.ipynb`](notebooks/04_resnet50.ipynb)

---

### 3️⃣ MobileNetV2 (Efficient Mobile Architecture)

MobileNetV2 uses depthwise separable convolutions and inverted residual blocks to reduce computation while preserving useful visual features.

**Architecture Overview:**

```text
Input (224 × 224 × 3)
    ↓
Rescaling to [-1, 1]
    ↓
MobileNetV2 (ImageNet pretrained, frozen, include_top=False)
    ↓
GlobalAveragePooling2D → 1,280 features
    ↓
Dense(256, ReLU) → BatchNorm → Dropout(0.4)
    ↓
Dense(128, ReLU) → Dropout(0.3)
    ↓
Dense(29, Softmax)
```

**Transfer Learning Strategy:**
- Frozen feature extraction followed by classification head training.
- Adam (learning rate = 0.001), maximum 10 epochs, EarlyStopping (patience = 3).
- Feature extraction batch size: 16; classifier batch size: 128.
- No backbone fine-tuning in this experiment.

**Key Advantages:**
- Strong balance between accuracy and model efficiency.
- Shortest total training pipeline time in this experiment.
- Smaller model file and faster batched inference than ResNet50 and VGG16.

**Notebook:** [`05_mobilenetv2.ipynb`](notebooks/05_mobilenetv2.ipynb)

---

### 4️⃣ VGG16 (Visual Geometry Group)

VGG16 is a deep convolutional architecture with five convolutional blocks. Its pretrained convolutional backbone is retained, while the original fully connected classifier is replaced with a custom head.

**Architecture Overview:**

```text
Input (224 × 224 × 3)
    ↓
VGG16-specific preprocessing
    ↓
VGG16 (ImageNet pretrained, frozen, include_top=False)
    ↓
GlobalAveragePooling2D → 512 features
    ↓
Dense(256, ReLU) → BatchNorm → Dropout(0.4)
    ↓
Dense(128, ReLU) → Dropout(0.3)
    ↓
Dense(29, Softmax)
```

**Transfer Learning Strategy:**
- Extract features using the frozen five-block convolutional backbone.
- Train the custom classification head using Adam (learning rate = 0.001).
- Maximum 10 epochs, EarlyStopping (patience = 3).
- Feature extraction batch size: 16; classifier batch size: 128.
- No gradual unfreezing or fine-tuning in this experiment.

**Notebook:** [`06_vgg16.ipynb`](notebooks/06_vgg16.ipynb)

---

## 📊 Performance Comparison

### 🏆 Overall Model Performance

The following results are measured on the same held-out test split of 8,700 images. Precision, recall, and F1-score use macro averaging across the 29 classes.

| Model | Test Accuracy | Precision | Recall | F1-Score | Best Validation Accuracy |
|---|---:|---:|---:|---:|---:|
| Custom CNN | 94.44% | 95.18% | 94.44% | 94.41% | 94.46% |
| **ResNet50** | **99.72%** | **99.73%** | **99.72%** | **99.72%** | **99.80%** |
| MobileNetV2 | 99.44% | 99.45% | 99.44% | 99.44% | 99.49% |
| VGG16 | 99.39% | 99.40% | 99.39% | 99.39% | 99.45% |

### 📈 Performance Visualization

![Model Performance Comparison](results/model_performance_comparison.png)

```text
ResNet50      ████████████████████████████████████████  99.72%
MobileNetV2   ████████████████████████████████████████  99.44%
VGG16         ████████████████████████████████████████  99.39%
Custom CNN    ██████████████████████████████████████    94.44%
```

### ⚡ Computational Efficiency

| Model | Training Pipeline Time (min) | Inference (ms/image) | Saved Model Size (MiB) |
|---|---:|---:|---:|
| Custom CNN | 83.66 | **4.66** | **4.97** |
| ResNet50 | 71.55 | 51.93 | 97.07 |
| **MobileNetV2** | **20.66** | 13.55 | 13.39 |
| VGG16 | 175.27 | 127.95 | 58.18 |

![Model Efficiency Comparison](results/model_efficiency_comparison.png)

For transfer learning models, training pipeline time includes feature extraction and classifier training. Inference time is the measured average processing time per image during batched prediction (including dataset loading and resizing), not a guaranteed single-image or webcam latency. Model size refers to the saved `.keras` file, not runtime RAM consumption.

### 💻 Accuracy and Loss Visualization

<details open>
<summary><strong>Custom CNN</strong></summary>

![CNN Accuracy and Loss](results/cnn_accuracy_loss.png)

</details>

<details>
<summary><strong>ResNet50</strong></summary>

![ResNet50 Accuracy and Loss](results/resnet50_accuracy_loss.png)

</details>

<details>
<summary><strong>MobileNetV2</strong></summary>

![MobileNetV2 Accuracy and Loss](results/mobilenetv2_accuracy_loss.png)

</details>

<details>
<summary><strong>VGG16</strong></summary>

![VGG16 Accuracy and Loss](results/vgg16_accuracy_loss.png)

</details>

The training curves for pretrained models describe classifier training on extracted features; the frozen backbones are not updated during these epochs.

**Complete results:** [`model_comparison.csv`](results/model_comparison.csv) · [`07_evaluation.ipynb`](notebooks/07_evaluation.ipynb)

---

## 🎯 Detailed Per-Class Performance

Each class has 300 examples in the held-out test split. The classification reports include class-wise precision, recall, F1-score, and support, as well as aggregate metrics.

| Model | Classification Report |
|---|---|
| Custom CNN | [View CSV](results/cnn_classification_report.csv) |
| ResNet50 | [View CSV](results/resnet50_classification_report.csv) |
| MobileNetV2 | [View CSV](results/mobilenetv2_classification_report.csv) |
| VGG16 | [View CSV](results/vgg16_classification_report.csv) |

These reports can also be explored through the Model Analytics page. Class-specific results should be interpreted from the actual reports, rather than inferred from overall accuracy.

---

## 🔍 Error Analysis

The number of correctly and incorrectly classified images is calculated from the reported test accuracies and the 8,700-image test set.

| Model | Correct Predictions | Incorrect Predictions |
|---|---:|---:|
| Custom CNN | 8,216 | 484 |
| **ResNet50** | **8,676** | **24** |
| MobileNetV2 | 8,651 | 49 |
| VGG16 | 8,647 | 53 |

### ResNet50 — Best Overall Model

![ResNet50 Confusion Matrix](results/resnet50_confusion_matrix.png)

ResNet50 achieved the lowest total number of errors. Its best validation accuracy of 99.80% also supports its selection as the default model for the application.

### Custom CNN

![CNN Confusion Matrix](results/cnn_confusion_matrix.png)

The baseline has the highest number of test errors, but its compact size and short inference time are useful for resource-constrained applications.

### MobileNetV2

![MobileNetV2 Confusion Matrix](results/mobilenetv2_confusion_matrix.png)

MobileNetV2 achieves accuracy close to ResNet50 with a considerably smaller saved model and lower computational cost.

### VGG16

![VGG16 Confusion Matrix](results/vgg16_confusion_matrix.png)

VGG16 produces strong classification results but requires the longest measured training pipeline and inference time.

### How to Interpret the Confusion Matrices

- Rows represent actual labels; columns represent predicted labels.
- Diagonal entries represent correct predictions.
- Off-diagonal entries indicate which labels are confused with one another.

### ⚠️ Evaluation Limitations

The randomly stratified split may contain visually similar photographs from the same capture session across different partitions. A high score on this test set does not establish equally high performance on unseen signers or new backgrounds. The current results do not constitute a signer-independent evaluation.

Additionally, J and Z require motion in ASL. Static image classification can recognize dataset examples of these letters, but cannot verify their full movements. Softmax confidence is not a calibrated guarantee of correctness.

---

## 📊 Comprehensive Model Comparison

### Strengths & Weaknesses

| Model | Strengths | Weaknesses | Suggested Use |
|---|---|---|---|
| **Custom CNN** | Smallest file (4.97 MiB); fastest batched inference (4.66 ms/image); no pretrained dependency | Lowest test accuracy (94.44%) | Lightweight baseline or limited computing resources |
| **ResNet50** | Highest test accuracy (99.72%) and validation accuracy (99.80%) | Largest file (97.07 MiB); slower than CNN and MobileNetV2 | Default model for accuracy-oriented recognition |
| **MobileNetV2** | 99.44% test accuracy; 13.39 MiB; shortest training pipeline | Slightly lower accuracy than ResNet50 | Efficient recognition and potential mobile deployment |
| **VGG16** | High test accuracy (99.39%); effective pretrained features | Longest training pipeline (175.27 min) and inference (127.95 ms/image) | Comparative deep learning experiment |

### 🏆 Model Selection

- **Default model:** ResNet50, selected by validation accuracy.
- **Efficiency alternative:** MobileNetV2, with test accuracy only 0.28 percentage points below ResNet50 and a model file approximately 7.25 times smaller.
- **Fastest and smallest model:** Custom CNN.

The selected model information is stored in [`results/best_model.json`](results/best_model.json), which the application uses to determine the default model.

---

## 🎨 Key Features

The Streamlit application is organized into six pages and is deployed on Streamlit Community Cloud. End-to-end functional testing of all features is recommended.

### 🏠 Home

- Overview of SignLearn AI and its educational purpose.
- Dataset statistics, number of models, and held-out test accuracy.
- Introduction to the four learning and analytics features.

### 📸 AI Recognition

- Upload a JPG, JPEG, or PNG image, or capture a still image with a camera.
- Choose one of four trained models.
- Display predicted class, model confidence, and the top five predictions.
- Display a low-confidence warning when the score is below the initial threshold of 70%.

### 📖 Learn ASL

- Explore the 26 alphabet letters through the learning gallery.
- View representative training images after learning assets are generated.
- Access supplementary ASL learning resources.
- Identify letters that require motion (J and Z).

### 🎯 Practice Quiz

- Receive randomly selected static alphabet gestures to reproduce.
- Submit an image for AI-generated feedback.
- Track correct answers, completed attempts, and success rate during the session.
- Retry low-confidence submissions without changing the score.
- J and Z are excluded from the static-image quiz.

### 📈 Model Analytics

- Compare test accuracy, macro precision, recall, and F1-score.
- Compare training pipeline time, batched inference, and saved model size.
- Explore accuracy/loss curves, confusion matrices, and classification reports for each architecture.

### ℹ️ About

- Academic project information, dataset details, development tools, and developer profile.

---

## 🚀 Installation

### Prerequisites

- Python 3.12 (the project was developed with Python 3.12.10).
- Git and pip.
- Visual Studio Code with Python and Jupyter extensions for notebook development.
- Sufficient storage for the dataset, packages, and model files if reproducing training.
- CPU supported; an appropriate GPU environment is optional for faster experimentation.

### Step 1: Clone Repository

```bash
git clone https://github.com/nahira08/signlearn-ai.git
cd signlearn-ai
```

### Step 2: Create a Virtual Environment (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### Step 3: Install Dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Use the versions compatible with your Python and the saved models. To reproduce the exact local environment, record the installed TensorFlow, Keras, and Streamlit versions before deployment.

### Step 4: Check the Trained Models

Ensure these files are available inside the `models/` directory:

```text
models/
├── class_names.json
├── cnn_model.keras
├── resnet50_model.keras
├── mobilenetv2_model.keras
└── vgg16_model.keras
```

The application also requires `results/best_model.json` and `results/model_comparison.csv`. If any model or evaluation artifact is missing from the repository, restore it from the local training outputs or reproduce it using the notebooks. Raw training images are not required for recognition once the models are available.

### Step 5: Prepare Learning Assets (Optional for Recognition)

```powershell
python utils/prepare_assets.py
```

This generates sample alphabet images from the dataset. KaggleHub retrieves the dataset into its local cache if necessary. Check dataset licensing and attribution requirements before publishing the generated assets.

### Step 6: Run the Streamlit Application

```powershell
python -m streamlit run app.py
```

Open the local URL displayed in the terminal (normally `http://localhost:8501`).

---

## 💻 Usage

### Using the Web Dashboard

1. Open the application and select **Recognition** in the sidebar.
2. Select the desired AI model (ResNet50 is the default).
3. Upload a clear image of an ASL hand gesture or capture a still image with the camera.
4. Click **Recognize Gesture** to display the prediction and confidence scores.
5. Explore **Learn ASL** and **Practice Quiz** for guided practice, or **Model Analytics** for evaluation results.

### Example Python Prediction

```python
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

models_dir = Path('models')

with open(models_dir / 'class_names.json') as file:
    classes = json.load(file)

model = tf.keras.models.load_model(
    models_dir / 'resnet50_model.keras',
    compile=False
)

with Image.open('path/to/hand_image.jpg') as image:
    image = ImageOps.exif_transpose(image).convert('RGB')
    image = np.asarray(image, dtype=np.float32)

image = tf.image.resize(image, (224, 224))
image = tf.expand_dims(image, axis=0)

# Preprocessing is already embedded in the saved model.
probabilities = model(image, training=False).numpy()[0]
index = int(np.argmax(probabilities))

print(f'Predicted class: {classes[index]}')
print(f'Confidence: {probabilities[index]:.2%}')
```

Run this example from the project root with a valid input image.

### Reproducing the Machine Learning Pipeline

Open the notebooks in order using the same Python environment:

| Step | Notebook | Purpose |
|---:|---|---|
| 1 | [01_eda.ipynb](notebooks/01_eda.ipynb) | Dataset analysis |
| 2 | [02_preprocessing.ipynb](notebooks/02_preprocessing.ipynb) | Stratified split and class mapping |
| 3 | [03_cnn.ipynb](notebooks/03_cnn.ipynb) | Custom CNN training |
| 4 | [04_resnet50.ipynb](notebooks/04_resnet50.ipynb) | ResNet50 feature extraction and training |
| 5 | [05_mobilenetv2.ipynb](notebooks/05_mobilenetv2.ipynb) | MobileNetV2 feature extraction and training |
| 6 | [06_vgg16.ipynb](notebooks/06_vgg16.ipynb) | VGG16 feature extraction and training |
| 7 | [07_evaluation.ipynb](notebooks/07_evaluation.ipynb) | Final evaluation and visualization |

To retrieve the data manually in Python:

```python
import kagglehub

path = kagglehub.dataset_download('grassknoted/asl-alphabet')
print(path)
```

The notebooks use KaggleHub's dataset cache; the original dataset is not intended to be committed to GitHub. Reproducing training may produce slightly different results depending on hardware and software versions.

---

## 🌐 Live Demo

### 🚀 Try SignLearn AI Online

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://signlearn-ai.streamlit.app/)

**Public demo:** [SignLearn AI — Interactive Learning Platform](https://signlearn-ai.streamlit.app/)

The app is hosted on Streamlit Community Cloud. Open the demo to explore ASL alphabet recognition, learning examples, practice quizzes, and model analytics without installing Python locally.

- Four selectable deep learning models for image recognition.
- Image upload and still-image camera capture.
- Interactive ASL alphabet learning and practice.
- Model comparison and evaluation visualizations.

**Local demo:** `http://localhost:8501` (after starting Streamlit locally).

Cloud startup time and model availability may depend on hosting resources. The application is an educational prototype, not a complete ASL interpreter.

---

## 📁 Project Structure

```text
signlearn-ai/
│
├── .streamlit/
│   └── config.toml                 # Application theme and settings
│
├── assets/
│   └── asl_examples/               # Optional generated learning images
│
├── models/
│   ├── class_names.json            # Ordered mapping of the 29 classes
│   ├── cnn_model.keras             # Trained Custom CNN
│   ├── resnet50_model.keras        # Trained ResNet50
│   ├── mobilenetv2_model.keras     # Trained MobileNetV2
│   └── vgg16_model.keras           # Trained VGG16
│
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_cnn.ipynb
│   ├── 04_resnet50.ipynb
│   ├── 05_mobilenetv2.ipynb
│   ├── 06_vgg16.ipynb
│   └── 07_evaluation.ipynb
│
├── results/
│   ├── split_manifest.csv
│   ├── best_model.json
│   ├── model_comparison.csv
│   ├── model_performance_comparison.png
│   ├── model_efficiency_comparison.png
│   ├── cnn_accuracy_loss.png
│   ├── resnet50_accuracy_loss.png
│   ├── mobilenetv2_accuracy_loss.png
│   ├── vgg16_accuracy_loss.png
│   ├── *_history.csv               # Per-model training history
│   ├── *_summary.json              # Per-model training summary
│   ├── *_confusion_matrix.png      # Per-model confusion matrix
│   └── *_classification_report.csv # Per-model classification report
│
├── utils/
│   └── prepare_assets.py           # Learning image preparation
│
├── app.py                         # Main Streamlit web application
├── requirements.txt               # Python dependencies
├── README.md                      # Project documentation
└── .gitignore                     # Excludes raw datasets and environment files
```

The structure reflects the completed machine learning workflow and the application implementation. Generated example assets are optional; actual repository contents depend on which local files have been committed.

---

## 🛠️ Technologies Used

### Deep Learning

![TensorFlow](https://img.shields.io/badge/TensorFlow-orange?logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-red?logo=keras&logoColor=white)

### Web Development

![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![CSS](https://img.shields.io/badge/Custom-CSS-1572B6?logo=css3&logoColor=white)

### Data Processing and Evaluation

![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Pillow](https://img.shields.io/badge/Pillow-Image%20Processing-blue)
![KaggleHub](https://img.shields.io/badge/KaggleHub-20BEFF?logo=kaggle&logoColor=white)

### Visualization

![Matplotlib](https://img.shields.io/badge/Matplotlib-Visualization-blue)
![Seaborn](https://img.shields.io/badge/Seaborn-Statistical%20Plots-6B8EAD)

### Development Environment

![Python](https://img.shields.io/badge/Python-3.12.10-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)
![VS Code](https://img.shields.io/badge/VS%20Code-Editor-007ACC)
![GitHub](https://img.shields.io/badge/GitHub-Version%20Control-181717?logo=github&logoColor=white)

---

## 📈 Future Improvements

### 🔮 Planned Features

1. Continuous webcam recognition with video frames rather than still-image capture.
2. Temporal gesture recognition for motion-based letters such as J and Z.
3. Hand localization and background-robust preprocessing.
4. More diverse learning examples and signer-independent validation.
5. Confidence calibration and improved feedback for uncertain predictions.
6. Persistent learning progress and additional exercises.
7. Mobile or edge deployment using a lightweight model.

### 🔬 Research Directions

- Compare frozen feature extraction with backbone fine-tuning.
- Evaluate cross-dataset and unseen-signer generalization.
- Investigate the impact of illumination, hand orientation, and background variation.
- Explore model compression and quantization for resource-efficient deployment.

---

## 📚 References

### Dataset

- grassknoted (Akash). *ASL Alphabet*. Kaggle. [Dataset page](https://www.kaggle.com/datasets/grassknoted/asl-alphabet)

### Model Architectures

- He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition*. CVPR. [Paper](https://arxiv.org/abs/1512.03385)
- Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. CVPR. [Paper](https://arxiv.org/abs/1801.04381)
- Simonyan, K., & Zisserman, A. (2015). *Very Deep Convolutional Networks for Large-Scale Image Recognition*. ICLR. [Paper](https://arxiv.org/abs/1409.1556)

### Tools and Learning Resources

- [TensorFlow Documentation](https://www.tensorflow.org/)
- [Keras Applications](https://keras.io/api/applications/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [ASL University — Lifeprint](https://www.lifeprint.com/)

---

## 👩‍💻 Contributors

### Project Developer

**Nur Aini** — Machine Learning & Web Application Developer

- NIM: 202410370110381
- Institution: Universitas Muhammadiyah Malang
- Course: Machine Learning (UAP)
- GitHub: [@nahira08](https://github.com/nahira08)

Project responsibilities include data analysis and preprocessing, training and evaluation of four deep learning models, Streamlit application development, and project documentation.

---

## 📝 License

A software license for this repository has not yet been confirmed. Refer to the original [ASL Alphabet dataset page](https://www.kaggle.com/datasets/grassknoted/asl-alphabet) for dataset licensing and attribution requirements. Third-party datasets, model weights, and libraries remain subject to their respective terms. This README does not grant additional rights to redistribute them.

---

## 🙏 Acknowledgments

- The ASL Alphabet dataset publisher and Kaggle for the dataset.
- TensorFlow and Keras for the deep learning framework and pretrained architectures.
- Streamlit for the web application framework.
- The Machine Learning course and Informatics Laboratory at Universitas Muhammadiyah Malang.
- The open-source community for tools and learning resources.

---

## 📞 Contact

### Project Links

- **Repository:** [SignLearn AI on GitHub](https://github.com/nahira08/signlearn-ai)
- **Dataset:** [ASL Alphabet on Kaggle](https://www.kaggle.com/datasets/grassknoted/asl-alphabet)
- **Live Demo:** [SignLearn AI on Streamlit Cloud](https://signlearn-ai.streamlit.app/)
- **Developer:** [Nur Aini — GitHub](https://github.com/nahira08)

---

<div align="center">
  <h3>⭐ Star this repository if you found it helpful!</h3>
  <p>Made for the Machine Learning Final Project — Universitas Muhammadiyah Malang.</p>
</div>

---

## 📊 Quick Stats

<div align="center">

| Metric | Value |
|---|---|
| Best Test Accuracy | 99.72% (ResNet50) |
| Best Validation Accuracy | 99.80% (ResNet50) |
| Best Macro F1-Score | 99.72% (ResNet50) |
| Models Trained | 4 |
| Gesture Classes | 29 |
| Source Training Images | 87,000 |
| Held-out Test Images | 8,700 |
| Fastest Batched Inference | 4.66 ms/image (Custom CNN) |
| Smallest Model | 4.97 MiB (Custom CNN) |
| Shortest Training Pipeline | 20.66 min (MobileNetV2) |

## 📝 License

The original source code of SignLearn AI is licensed
under the MIT License. See the [LICENSE](LICENSE)
file for details.

The ASL Alphabet dataset and its sample images are
subject to their original GPL-2.0 license.

Third-party assets and pretrained weights remain
subject to their respective license terms.
</div>

---

**Last Updated:** December 2026
