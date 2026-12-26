# Skin Disease Classifier

A convolutional neural network that sorts dermatoscope images into seven kinds of skin lesion, built with Python, TensorFlow and OpenCV.

> **For education only.** This project has no medical or clinical evidence behind it and has not been reviewed by doctors. Do not use it to diagnose anything. See a doctor about any skin change that worries you.

## How it works

1. **Clean the image** (`preprocess.py`): crop to a square, resize to 64 x 64, then find dark hairs with a black-hat filter and paint over them with inpainting.
2. **Augment it** (`train.py`): random flips, rotations, zoom and contrast, applied only during training.
3. **Classify it**: four convolution blocks (32 to 256 filters) with batch normalisation, then global average pooling, dropout and a softmax layer.
4. **Handle imbalance**: most images are common moles, so rare classes get a higher weight in the loss.
5. **Measure it properly**: accuracy, balanced accuracy, recall for each class and a confusion matrix, compared with always guessing the most common class.

## Dataset

[DermaMNIST](https://medmnist.com/) at 64 x 64, part of MedMNIST v2 and based on HAM10000. It has 10,015 images: 7,007 for training, 1,003 for validation and 2,005 for testing. The licence is CC BY-NC 4.0, so it is for non-commercial use.

The classes are actinic keratosis, basal cell carcinoma, benign keratosis, dermatofibroma, melanoma, melanocytic nevus and vascular lesion.

## Results

Measured on the 2,005 test images after one full training run on a Google Colab T4 GPU.

| Measure | Result |
| --- | --- |
| Accuracy | 74.7% |
| Always guessing the most common class | 66.9% |
| Balanced accuracy | 61.8% |

| Class | Recall |
| --- | --- |
| Vascular lesion | 86.2% |
| Melanocytic nevus | 82.8% |
| Actinic keratosis | 65.2% |
| Benign keratosis | 59.1% |
| Melanoma | 57.4% |
| Basal cell carcinoma | 51.5% |
| Dermatofibroma | 30.4% |

The model misses about 4 in 10 melanomas, which is far from good enough for medical use.

## Run it

**In the browser, with a free GPU:** [open the notebook in Google Colab](https://colab.research.google.com/github/ankiichakraborty-cyber/skin-disease-classifier/blob/main/train_colab.ipynb), choose a GPU runtime and select Run all.

**On your computer:**

```bash
git clone https://github.com/ankiichakraborty-cyber/skin-disease-classifier.git
cd skin-disease-classifier
pip install -r requirements.txt
python train.py
python predict.py lesion.jpg
python export_web.py
```

The dataset downloads on the first run and is checked against its published checksum. `export_web.py` saves the model as ONNX, with random test samples, for a browser demo.

## Tests

```bash
pytest
```

The tests cover hair removal, class weights, the model output and a short training run on made-up images.

## Limitations

- **Overlap between splits.** [Abhishek et al. (2025)](https://arxiv.org/abs/2401.14497) found photos of the same lesion in both the training and test sets of DermaMNIST, so test scores can look better than they should. Splitting HAM10000 by lesion would fix this.
- **Small images.** Fine detail is lost at 64 x 64.
- **Limited data.** The model only knows seven classes, and may work less well on skin tones and cameras that are rare in the dataset.

## Credit

- Yang et al., *MedMNIST v2*, Scientific Data, 2023
- Tschandl et al., *The HAM10000 dataset*, Scientific Data, 2018
