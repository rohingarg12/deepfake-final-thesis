# deepfake-final-thesis
Here’s a clean, **publication-ready README** for your full deepfake detection pipeline, summarizing **what it does, main dependencies, folder structure, and usage**. You can modify/shorten as needed!

---

# Deepfake Detection Pipeline (ResNet + Xception + ViT + BiLSTM)

This repository implements an end-to-end **deepfake detection framework** using ensemble feature fusion and temporal modeling. The pipeline combines **ResNet-50, XceptionNet, and Vision Transformer (ViT)** for per-frame feature extraction and fuses their outputs with a **BiLSTM-Attention classifier** for robust video-level deepfake classification. Results include ROC, F1, ablation studies, and cross-dataset evaluation.

---

## 1. Features

* **Automatic feature extraction** from face crops using ResNet-50, XceptionNet, and ViT.
* **Sequence grouping**: Groups features by video, sliding window of frames for temporal learning.
* **Feature fusion**: Concatenates multi-model features for each frame sequence.
* **BiLSTM with Attention**: Temporal modeling and attention-based pooling.
* **Ablation study ready**: Evaluate individual models, fusions, and full ensemble.
* **Publication-quality metrics**: Accuracy, F1, ROC-AUC, confusion matrix, PR curve, classification report.
* **Cross-dataset testing**: Validates generalization across FaceForensics++ and DFD datasets.

---

## 2. Folder Structure

```
/content/
    faces_ff_fake/
    faces_ff_real/
    faces_dfd_fake/
    faces_dfd_real/
    ff_fake_features/
    ff_real_features/
    dfd_fake_features/
    dfd_real_features/
    ff_fake_vit_features/
    ... (other feature folders)
    X_*_fused_seq.npy
    y_*_fused_seq.npy
    train_video_ids_resnet.npy
    val_video_ids_resnet.npy
    best_bilstm_attn_model.pt
    model_metrics.json
    training_logs.pkl
```

---

## 3. Dependencies

* Python 3.8+
* **PyTorch** (>=1.10)
* **Torchvision**
* **timm** (for ViT/Xception models)
* **numpy, scikit-learn, matplotlib, seaborn**
* **Pillow**, **tqdm**

Install requirements:

```bash
pip install torch torchvision timm scikit-learn matplotlib seaborn pillow tqdm
```

---

## 4. Pipeline Steps

### A. Data Preparation

* Unzip and organize face crops:
  `faces_ff_fake/`, `faces_ff_real/`, `faces_dfd_fake/`, `faces_dfd_real/`
* List and group images by video.

### B. Feature Extraction

* **ResNet-50/XceptionNet**: Per-frame feature vectors saved as `.npy` files.
* **ViT**: Extract CLS token features for each frame.

### C. Sequence Grouping

* Group features by video, create sliding window sequences (`n_frames=5`).
* Save as `X_*_resnet_seq.npy`, `X_*_xcep_seq.npy`, `X_*_vit_seq.npy`.

### D. Feature Fusion

* Concatenate features across models to form shape: `(num_sequences, n_frames, 4864)`
* Save as `X_*_fused_seq.npy`, with matching `y_*_fused_seq.npy`.

### E. Clean Train/Val Split

* Split by **video IDs** to ensure no overlap between train and validation.
* Save split arrays and video ID lists for reproducibility.

### F. Model Training

* `BiLSTMAttention` model (or plain BiLSTM for ablation) with dropout, label smoothing, and weight decay.
* Monitors early stopping via val loss.
* Plots and saves loss/accuracy curves.

### G. Evaluation & Saving Results

* Computes accuracy, F1, ROC-AUC, confusion matrix, PR curve.
* Saves metrics, predictions, and trained model for publication.
* Bar chart for ablation study performance comparison.

---

## 5. Key Scripts & Usage

* **Feature Extraction:**
  Run per split for ResNet, Xception, ViT.
  *See code blocks with `extract_features`, `extract_vit_features`.*

* **Sequence/Grouping:**
  Use `group_features_by_video_with_ids(...)` for all splits.

* **Data Fusion:**
  Concatenate features per split as shown in provided code.

* **Train/Val Split:**
  Use video-level split to avoid data leakage.

* **Training:**

  ```python
  model = BiLSTMAttention(input_dim=4864, hidden_dim=128, attn_dim=128, dropout_p=0.5)
  # ... Training loop as above ...
  ```

* **Testing & Evaluation:**
  Run the test/eval script provided (see earlier answer).

* **Saving:**

  ```
  torch.save(model.state_dict(), '/content/bilstm_ensemble_final.pth')
  np.save('/content/y_true.npy', y_true)
  np.save('/content/y_pred.npy', y_pred)
  np.save('/content/y_proba.npy', y_proba)
  ```

---

## 6. Results & Ablation Study

* **Individual models**: ResNet/Xception/ViT evaluated alone.
* **Fusions**: Pairwise and full ensemble.
* **Temporal modeling**: With/without BiLSTM and attention.
* **All results visualized** in grouped bar charts (Accuracy/F1/AUC).

---

## 7. Citation

If you use this code, please cite our implementation/paper.

---

## 8. Author & Contact

M.Tech Thesis Project
Thapar University, Patiala
For issues/queries: \[rohin.garg12@gmail.com]



---
