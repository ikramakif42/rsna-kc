# Pure Vision Full-Fit Teacher-Student Pipeline

This directory contains the complete, decoupled two-stage architecture for training on 100% of all 4,407 training studies and submitting to Kaggle with zero retraining during competition inference.

---

## 1. Single-Sentence Configuration Summary

> **EfficientNet-B0, native 224x224, 2.5D Alt-AIP (mean/max/min, p1–p99 scaled), Attention Triad Teacher (Sub-19 ECA-Net k=5 + Sub-17 CoordAttn + Sub-20 CBAM) trained on 100% of 58 gold studies, pure vision soft continuous pseudo-labeling with ensemble variance uncertainty weights on 4,349 unlabeled studies (no text reports, no hard thresholding), 100% full-fit Noisy Student training on all 4,407 combined studies (zero out-of-fold holdout, gold weight 1.0, distillation ramp), unfreeze features[8] with differential LR (1e-5 backbone, 5e-4 head), dual GAP+GMP pooling (2560d), dropout 0.40, RandAugment spatial perturbations with CutMix 0.30, AdamW cosine decay over 12 epochs, export 3 independent plane checkpoints (student_sagittal.pth, student_coronal.pth, student_axial.pth), private Kaggle dataset upload, and fast offline test inference with safe 1.03x zoom TTA in under 3 minutes.**

---

## 2. File Index

| File | Purpose | Environment | Execution Time |
| :--- | :--- | :--- | :---: |
| [train_student.py](file:///d:/Research/RSNA%20Knee%20Challenge/tests/teacher-student/train_student.py) | Full-Fit Training Script | Local GPU / Kaggle Training Notebook | ~45–60 min (4,407 studies) |
| [train_student.ipynb](file:///d:/Research/RSNA%20Knee%20Challenge/tests/teacher-student/train_student.ipynb) | Full-Fit Training Notebook | Kaggle Notebook (`Internet: ON`) | ~45–60 min |
| [submission_student.py](file:///d:/Research/RSNA%20Knee%20Challenge/tests/teacher-student/submission_student.py) | Fast Submission Script | Kaggle Competition Submission | **< 3 minutes** |
| [submission_student.ipynb](file:///d:/Research/RSNA%20Knee%20Challenge/tests/teacher-student/submission_student.ipynb) | Fast Submission Notebook | Kaggle Competition (`Internet: OFF`) | **< 3 minutes** |

---

## 3. The 3-Step Execution Workflow

### Step 1: Run the Training Pipeline
Execute [train_student.ipynb](file:///d:/Research/RSNA%20Knee%20Challenge/tests/teacher-student/train_student.ipynb) in a standard Kaggle GPU notebook (or run `python train_student.py` locally).
- Trains the Attention Triad Teacher on 100% of the 58 gold studies.
- Distills continuous soft pseudo-labels and uncertainty weights across the 4,349 unlabeled studies.
- Trains the Student model on 100% of all 4,407 studies.
- Exports 3 weights files to `/kaggle/working/student_weights/`:
  - `student_sagittal.pth` (~21 MB)
  - `student_coronal.pth` (~21 MB)
  - `student_axial.pth` (~21 MB)
- Download these 3 files.

### Step 2: Create a Private Kaggle Dataset
1. In your Kaggle account, go to **Datasets $\rightarrow$ New Dataset**.
2. Title it: `rsna-knee-student-weights`.
3. Set Visibility: **Private**.
4. Upload `student_sagittal.pth`, `student_coronal.pth`, and `student_axial.pth`.
5. Click **Create**. (Kaggle mounts it at `/kaggle/input/rsna-knee-student-weights/`).

### Step 3: Submit to Competition
1. Create a new notebook using [submission_student.ipynb](file:///d:/Research/RSNA%20Knee%20Challenge/tests/teacher-student/submission_student.ipynb).
2. Attach:
   - Competition Data: `rsna-knee-abnormality-detection`
   - Your Private Dataset: `rsna-knee-student-weights`
3. Click **Submit to Competition**.
- The script skips all training, loads your trained checkpoints directly, runs vectorized test inference with safe TTA ($1.03\times$), and writes `submission.csv` in **under 3 minutes** with zero risk of timeout.

---

## 4. Benchmark Verification

- **Submission 25 Public Leaderboard:** **0.683** (All-Time #1 Peak).
- **Gain:** $+0.015$ over 58-study ceiling (Sub-19/24 at 0.669/0.668), $+0.092$ over Sub-1 baseline (0.591).
- **Inference Runtime:** < 3 minutes on Kaggle hidden test set.

