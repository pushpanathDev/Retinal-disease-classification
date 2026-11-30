# Retinal Disease Classification (Rebuild)

Classifying fundus (retina) photographs into **cataract, diabetic retinopathy, glaucoma, and normal** with PyTorch.
I rebuilt this from scratch to do it properly: leakage-free data splits, a custom CNN baseline, transfer learning, an honest evaluation, and Grad-CAM explainability.

**Headline:** EfficientNet-B0 reaches **92.9% test accuracy (macro F1 0.93)**.
The more honest number is **85.1% on a same-source subset**: this public dataset mixes image sources in a way that inflates scores, and the project measures that directly.

---

## Results (test set, 604 images, used once)

| Model | Params | Training recipe | Val acc | Test acc | Macro F1 | Glaucoma recall | Same-source (ODIR) acc |
|---|---|---|---|---|---|---|---|
| Custom CNN (baseline) | 390K | Adam, fixed LR, 25 epochs | 84.9% (unstable) | – | – | – | – |
| Custom CNN v2 | 390K | AdamW + cosine LR, 40 epochs | 87.9% | 85.6% | 0.850 | 66.7% | 73.0% |
| **EfficientNet-B0** | 4.0M | ImageNet-pretrained, 2-stage fine-tune | **93.4%** | **92.9%** | **0.929** | **90.8%** | **85.1%** |

Per-class scores for EfficientNet-B0 on the test set:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Cataract | 0.972 | 0.966 | 0.969 |
| Diabetic retinopathy* | 1.000 | 0.981 | 0.990 |
| Glaucoma | 0.848 | 0.908 | 0.877 |
| Normal | 0.896 | 0.863 | 0.879 |

\* The diabetic retinopathy score is inflated by its image source. See "Key findings".

![Confusion matrix](images/confusion_matrix.png)

---

## Key findings

**1. Data leakage risks, fixed before training**
- 2 images appear under both *cataract* and *glaucoma* (conflicting labels). All 4 files were removed.
- 1,203 patients have more than one image (usually both eyes). The data was split **by patient**, so a person's two eyes never end up in different sets.
- Patient IDs collide across source datasets (e.g. "1084" exists in two sources), so a patient is identified by source + ID.

**2. The image source is confounded with the label**

| Class | Image sources in this dataset |
|---|---|
| Diabetic retinopathy | EyePACS only |
| Normal | ODIR only |
| Cataract | ODIR + two other sources |
| Glaucoma | ODIR + two other sources |

A model can partly predict the class by recognising the camera or source instead of the disease.
So I report a **same-source score**: cataract vs glaucoma vs normal on ODIR images only, where all three share a source.
On that subset, EfficientNet-B0 scores **85.1%** (custom CNN: 73.0%), and glaucoma drops to **F1 0.65**.
On non-ODIR images, glaucoma is 98% correct because there it only has to be told apart from cataract.

**3. Grad-CAM: what the model looks at**

![Grad-CAM glaucoma](images/gradcam_glaucoma.png)

- **Correct glaucoma:** attention on the **optic disc**, the clinically correct region.
- **Normal predicted as glaucoma:** attention is also on the disc. The model looks in the right place but misjudges cup size at 224px.
- **Missed glaucoma:** attention is off the disc, on washed-out or overexposed images where the disc is faint.
- **Cataract:** broad central attention, consistent with haze over the whole image.

![Grad-CAM diabetic retinopathy](images/gradcam_dr.png)

- **Diabetic retinopathy:** in most correct DR images, attention falls on the **rim notch** (a camera marker typical of EyePACS) or on the image edges and corners, not on lesions.
  The 98–99% DR score is therefore largely a **source shortcut**. It can't be separated in this dataset because DR comes from only one source.

---

## Method

**Data:** [Eye Diseases Classification (Kaggle)](https://www.kaggle.com/datasets/gunavenkatdoddi/eye-diseases-classification), 4,217 images in 4 classes.
After cleaning: 4,213 images, 2,999 patient groups.
Split with `StratifiedGroupKFold` (grouped by patient, stratified by class + source): **train 3,005 / val 604 / test 604**.

**Preprocessing and augmentation**
- Resize the shorter side to 224 and center-crop 224×224, so the round retina keeps its shape.
- Training only: horizontal flip, ±15° rotation, brightness/contrast/saturation jitter.
- No blur, because blur mimics cataract haze and would effectively corrupt labels.
- Normalised with ImageNet mean/std.

**Custom CNN:** 4 × [Conv 3×3 → BatchNorm → ReLU → MaxPool] (32 → 64 → 128 → 256 channels), global average pooling, dropout 0.3, then a linear layer to 4 classes (389,924 parameters).
- Baseline: Adam with a fixed LR of 0.001. Validation accuracy swung between 56% and 85% between epochs.
- v2: AdamW (weight decay 1e-4) with a cosine LR schedule over 40 epochs gave a stable curve and 87.9% val accuracy, with the same architecture.

**Transfer learning (EfficientNet-B0, ImageNet weights)**
1. Freeze the backbone and train only the new 4-class head (5,124 weights, 5 epochs, LR 1e-3): **81.6% val**.
2. Unfreeze everything and fine-tune (AdamW, LR 1e-4, cosine, 20 epochs): **93.4% val**. The best checkpoint (epoch 9) was also the lowest validation loss.

**Evaluation:** the test set was used once, for the final models only. Metrics: accuracy, per-class precision/recall/F1, macro F1, confusion matrix, accuracy per source, and the same-source ODIR subset.

**Explainability:** Grad-CAM on the last convolutional layer of EfficientNet-B0.

### Learning curves

| Custom CNN v2 | EfficientNet-B0 |
|---|---|
| ![](images/curves_custom_v2.png) | ![](images/curves_effnet.png) |

---

## Limitations and next steps

- **Source confounding:** the dataset can't fully separate disease from image source, especially for DR.
  Next steps: mask everything outside the retina circle (removes rim notches and crop cues), and train DR on same-source images such as ODIR-5K diabetes cases.
- **Glaucoma vs normal (same source):** errors split into resolution problems (false alarms on the disc) and image-quality problems (misses on faint discs).
  Next steps: higher input resolution (e.g. 384px) and contrast enhancement (CLAHE), selected on validation only.
- Results come from a single split with a fixed seed. Cross-validation would give confidence intervals.
- This is a learning project, not a medical device.

---

## Repository structure

```
retinal-disease-classification/
├── README.md
├── requirements.txt
├── notebook/
│   └── retinal_disease_classification.ipynb
├── splits/            # train.csv, val.csv, test.csv (exact split used)
├── models/            # effnet_b0_best.pt, custom_cnn_v2_best.pt
└── images/            # curves, confusion matrix, Grad-CAM figures
```

## How to run

1. Open the notebook on Kaggle and add the dataset above as input.
2. Settings → Accelerator: **GPU T4**, Internet: **On** (to download the pretrained weights).
3. Run all cells. Training takes about 35 minutes on a T4.

## Tech stack

Python · PyTorch · torchvision · scikit-learn · pandas · Matplotlib · Pillow · Kaggle (T4 GPU)
