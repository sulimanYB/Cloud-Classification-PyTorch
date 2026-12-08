# Cloud Image Classification Using PyTorch

A convolutional neural network (CNN) built from scratch
using PyTorch to classify cloud images into seven categories.

## 1. Dataset

The dataset contains 960 images across seven classes.

| Dataset | Images |
|---|---:|
| Training | 379 |
| Validation | 95 |
| Test | 486 |
| Total | 960 |

The original training dataset is divided using an 80/20
stratified split.

**Dataset source:** [DataCamp Cloud Dataset (ZIP download)](https://assets.datacamp.com/production/repositories/6312/datasets/8a96624719a082926c7fad09e235f78a9f63656b/clouds.zip)

### Class Distribution

![Class Distribution](results/class_distribution.png)

### Sample Images

![Sample Images](results/sample_images.png)

## 2. Data Preprocessing

- Resize images to 64 × 64 pixels.
- Apply random horizontal flipping, rotation and autocontrast
  to training images.
- Convert images to PyTorch tensors.
- Create DataLoaders with a batch size of 16.

Data augmentation is applied only to the training dataset.

## 3. CNN Architecture

The model consists of two convolutional blocks followed
by a fully connected classification layer.

| Layer | Output Shape |
|---|---|
| Input | (B, 3, 64, 64) |
| Conv2d + ELU | (B, 32, 64, 64) |
| MaxPool2d | (B, 32, 32, 32) |
| Conv2d + ELU | (B, 64, 32, 32) |
| MaxPool2d | (B, 64, 16, 16) |
| Flatten | (B, 16384) |
| Linear | (B, 7) |

B represents the batch size.

The model contains 134,087 trainable parameters.

### Training Configuration

| Parameter | Value |
|---|---|
| Optimiser | Adam |
| Loss function | CrossEntropyLoss |
| Learning rate | 0.001 |
| Batch size | 16 |
| Maximum epochs | 30 |
| Early stopping patience | 5 |

Early stopping occurred at epoch 15, with the lowest
validation loss of 1.0336 achieved at epoch 10.

### Learning Curves

![Learning Curves](results/learning_curves.png)

## 4. Model Evaluation

| Metric | Result |
|---|---:|
| Test accuracy | 60.91% |
| Macro precision | 0.6660 |
| Macro recall | 0.6770 |
| Macro F1-score | 0.6491 |
| Weighted F1-score | 0.6027 |

### Confusion Matrix

![Confusion Matrix](results/confusion_matrix.png)

Clear sky and stratiform clouds were classified well.
The model struggled to distinguish between some visually
similar cloud categories and tended to overpredict
high cumuliform clouds.

The small dataset and class imbalance are the main
limitations of this project.

The test dataset was examined during earlier experiments,
so these results should not be considered a fully independent
final assessment.

## 5. Project Structure

```text
Cloud-Classification-PyTorch/
├── notebooks/
│   └── cloud_classification.ipynb
├── results/
│   ├── class_distribution.png
│   ├── sample_images.png
│   ├── learning_curves.png
│   └── confusion_matrix.png
├── data/
├── models/
├── requirements.txt
├── .gitignore
└── README.md
```

The raw dataset and trained model weights are excluded
from version control.

## 6. Installation and Usage

Install the required libraries:

```bash
pip install -r requirements.txt
```

Download the [DataCamp Cloud Dataset](https://assets.datacamp.com/production/repositories/6312/datasets/8a96624719a082926c7fad09e235f78a9f63656b/clouds.zip)
and extract it into the `data/` directory.

Ensure the dataset follows this directory structure:

```text
data/clouds/
├── clouds_train/
│   └── class folders/
└── clouds_test/
    └── class folders/
```

Create a `models/` directory at the project root.

Open `notebooks/cloud_classification.ipynb` in VS Code,
select the Python environment and run all cells.

The notebook uses `notebooks/` as its working directory.
The trained model is saved in `models/` and the figures
are saved in `results/`.