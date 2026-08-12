# Plant Disease Classification: Vision Transformer vs. Inception-V3 (from scratch)

A from-scratch implementation of a Vision Transformer for tomato leaf disease classification, trained and evaluated head-to-head against an equally from-scratch Inception-V3, on a 10-class, class-imbalanced tomato leaf image dataset.

**Institution:** University of Tehran, School of Electrical and Computer Engineering
**Course:** Neural Networks and Deep Learning
**Author:** Babak Hosseini Mohtasham
**Full report:** [`CA5_Q1_report.pdf`](./CA5_Q1_report.pdf)
**Assignment specification:** [`NNDL_HW5.pdf`](./NNDL_HW5.pdf)
**Reference paper:** [`agronomy-14-00327.pdf`](./agronomy-14-00327.pdf) *(Vision Transformer for plant disease detection, Agronomy 2024)*

---

## Overview

Vision Transformers are typically evaluated after large-scale pretraining, which can make it hard to isolate how much of their performance comes from the architecture itself versus the pretraining data. This project instead trains both a Vision Transformer and an Inception-V3 CNN **entirely from random initialization** on the same, relatively small, class-imbalanced tomato leaf disease dataset — isolating the comparison to architecture and training procedure rather than pretraining advantage.

**Objectives:**

1. Prepare a 10-class tomato leaf disease dataset (nine diseases plus a healthy class), including handling class imbalance via targeted oversampling and applying data augmentation.
2. Train an Inception-V3 classifier from scratch (no ImageNet pretraining) as a strong convolutional baseline.
3. Implement a Vision Transformer from scratch — patch extraction, patch/position embedding, and stacked multi-head self-attention transformer blocks — following the standard ViT design, without pretrained weights.
4. Evaluate both models with per-class and aggregate accuracy, precision, recall, and F1-score, and compare their relative performance under matched (from-scratch) training conditions.

## Methodology

| Component | Description |
|---|---|
| **Dataset** | 10-class tomato leaf image dataset (nine diseases + healthy), ~373–1,000 images per class before oversampling; loaded via the Hugging Face `datasets` library |
| **Class balancing** | The two most underrepresented classes are oversampled (with augmentation) up to match the majority class count before training |
| **Augmentation** | Random brightness, rotation, zoom, and horizontal flip, applied via Keras preprocessing layers, with per-channel normalization computed from the training set |
| **Inception-V3 baseline** | `tf.keras.applications.InceptionV3` with `weights=None` (randomly initialized, not ImageNet-pretrained), trained end-to-end at 75×75 resolution |
| **Vision Transformer** | Implemented from scratch: an image-to-patch extraction layer, a learned patch + positional embedding layer, and 8 stacked transformer blocks (multi-head self-attention + feed-forward, both with residual connections and layer normalization), trained end-to-end at 64×64 resolution with a patch size of 6 |
| **Training** | Both models trained for 30 epochs with Adam (lr = 1e-3, weight decay = 1e-4), batch size 256, sparse categorical cross-entropy loss |

## Repository Structure

| File | Description |
|---|---|
| [`NNDL_CA5_1.ipynb`](./NNDL_CA5_1.ipynb) | Complete implementation: dataset preparation and class balancing, the Inception-V3 baseline, the from-scratch ViT, and full evaluation for both models. All cells were executed and outputs preserved. |
| [`CA5_Q1_report.pdf`](./CA5_Q1_report.pdf) | Written report: methodology, results, and discussion |
| [`NNDL_HW5.pdf`](./NNDL_HW5.pdf) | Original assignment specification |
| [`agronomy-14-00327.pdf`](./agronomy-14-00327.pdf) | Reference paper on Vision Transformers for plant disease detection |

### Notebook outline

1. Prepare the dataset — load and inspect the tomato leaf dataset, visualize class distribution, oversample underrepresented classes, define augmentation
2. Inception-V3 — build, train, and evaluate the from-scratch CNN baseline
3. ViT — implement patch extraction/embedding and transformer blocks, then train and evaluate the from-scratch Vision Transformer

## Key Results

**The from-scratch Vision Transformer outperformed the from-scratch Inception-V3 on every aggregate metric:**

| Model | Accuracy | Precision (macro) | Recall (macro) | F1-score (macro) |
|---|---|---|---|---|
| Inception-V3 (from scratch) | 91.9% | 0.926 | 0.926 | 0.919 |
| **Vision Transformer (from scratch)** | **94.0%** | **0.941** | **0.941** | **0.940** |

This is a notable result given that ViTs are usually considered data-hungry and reliant on large-scale pretraining to outperform CNNs; here, with no pretraining for either model and a comparatively small, imbalanced 10-class dataset, the from-scratch ViT still edged out the from-scratch CNN by roughly 2 accuracy points.

**Per-class performance was more consistent for the ViT.** The Inception-V3 model's weakest class (`Tomato_Late_blight`) reached only 78% recall, while the ViT's weakest class on the same metric reached 87% — suggesting the transformer's attention-based patch representations generalized somewhat more evenly across visually similar disease categories, though both models performed strongly (≥90% F1) on most classes.

**Both models benefited from the class-balancing and augmentation strategy**, with the two originally underrepresented classes (`Tomato_Leaf_Mold`, `Tomato__Tomato_mosaic_virus`) reaching some of the highest per-class F1 scores for both models after oversampling, rather than lagging behind as the minority classes typically would without intervention.

## Reproducing the Results

The notebook was developed for Google Colab and uses TensorFlow/Keras for both models.

1. Open [`NNDL_CA5_1.ipynb`](./NNDL_CA5_1.ipynb) in Google Colab or Jupyter.
2. Run all cells from top to bottom. Dependencies (`datasets`, `torchinfo`) and the dataset (`ArianFiroozi/NNDL_HW5_S2025`, via Hugging Face `datasets`) are fetched within the notebook.
3. A GPU runtime is recommended — both models are trained for 30 epochs at moderate batch size.
4. All outputs (training curves, class distribution plots, patch visualizations, and full per-class evaluation tables for both models) are already preserved in the notebook and can be reviewed directly on GitHub without re-execution.

## Notes on Scope

- Both models are trained entirely from random initialization (no pretrained weights), so this comparison isolates architectural and training differences rather than measuring either model's best achievable performance with pretraining.
- The dataset is a 10-class tomato-leaf subset (nine diseases plus healthy) drawn from a Hugging Face dataset derived from PlantVillage-style imagery, rather than the full multi-crop PlantVillage dataset.
- Class imbalance in the raw data (ranging from 373 to 1,000 images per class) is addressed via targeted oversampling of the two smallest classes before training, applied identically for both models to keep the comparison fair.
