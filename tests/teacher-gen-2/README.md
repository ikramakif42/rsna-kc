# Generation-2 Iterative Self-Training (Lever 3 Pipeline)

This directory contains the complete pipeline for **Generation-2 Iterative Self-Training (Lever 3)**.

---

## 1. Single-Sentence Configuration Summary

> **EfficientNet-B0, native 224x224, 2.5D Alt-AIP (mean/max/min, p1–p99 scaled), Sub-25 Student model suite (0.683 LB) promoted to Generation-2 Teacher, pure vision multi-view TTA re-distillation on 4,349 unlabeled studies with cross-view variance uncertainty weighting, 100% full-fit Generation-2 Noisy Student training on all 4,407 combined studies (zero out-of-fold holdout, gold weight 1.0, distillation ramp), unfreeze features[8] with differential LR (1e-5 backbone, 5e-4 head), dual GAP+GMP pooling (2560d), Dropout 0.45, RandAugment affine perturbations with CutMix 0.30, AdamW cosine decay over 12 epochs, export 3 independent plane checkpoints (student_gen2_sagittal.pth, student_gen2_coronal.pth, student_gen2_axial.pth), private Kaggle dataset upload, and fast offline test inference with safe 1.03x zoom TTA in under 3 minutes.**

---

## 2. File Index

| File | Purpose | Environment | Execution Time |
| :--- | :--- | :--- | :---: |
| [train_gen2.py](file:///d:/Research/RSNA%20Knee%20Challenge/tests/teacher-gen-2/train_gen2.py) | Gen-2 Distillation & Training Script | Local GPU / Kaggle Training Notebook | ~45–60 min (4,407 studies) |
| [train_gen2.ipynb](file:///d:/Research/RSNA%20Knee%20Challenge/tests/teacher-gen-2/train_gen2.ipynb) | Gen-2 Distillation & Training Notebook | Kaggle Notebook (`Internet: ON`) | ~45–60 min |
| [sub26.py](file:///d:/Research/RSNA%20Knee%20Challenge/submissions/sub26/sub26.py) | Sub-26 Fast Inference Script | Kaggle Competition Submission | **< 3 minutes** |
| [sub26.ipynb](file:///d:/Research/RSNA%20Knee%20Challenge/submissions/sub26/sub26.ipynb) | Sub-26 Fast Submission Notebook | Kaggle Competition (`Internet: OFF`) | **< 3 minutes** |

---

## 3. The 3-Step Execution Workflow

### Step 1: Run the Gen-2 Training Pipeline
1. In a Kaggle GPU notebook (or locally), open [train_gen2.ipynb](file:///d:/Research/RSNA%20Knee%20Challenge/tests/teacher-gen-2/train_gen2.ipynb).
2. Attach:
   - Competition Data: `rsna-knee-abnormality-detection`
   - Your Existing Sub-25 Student Weights: `rsna-knee-student-weights` (containing `student_sagittal.pth`, `student_coronal.pth`, `student_axial.pth`).
3. Run the notebook:
   - Loads Sub-25 student models as the Gen-2 Teacher ensemble.
   - Re-evaluates all 4,349 unlabeled studies across Sagittal, Coronal, and Axial views + $1.03\times$ TTA to generate lower-entropy, higher-fidelity soft pseudo-labels and uncertainty weights.
   - Trains the Generation-2 Student on 100% of all 4,407 studies with CutMix ($p=0.30$) and RandAugment.
   - Exports 3 updated checkpoints to `/kaggle/working/student_gen2_weights/`:
     - `student_gen2_sagittal.pth` (~21 MB)
     - `student_gen2_coronal.pth` (~21 MB)
     - `student_gen2_axial.pth` (~21 MB)
4. Download the 3 new checkpoint files.

### Step 2: Upload Gen-2 Weights to Your Existing Dataset
You do **not** need to create a new dataset. Simply add the 3 new files to your existing `rsna-knee-student-weights` dataset:
1. In your Kaggle account, navigate to your existing dataset: **`rsna-knee-student-weights`**.
2. Click **New Version** (or edit files).
3. Upload the 3 downloaded Gen-2 files alongside your Gen-1 files:
   - `student_gen2_sagittal.pth`
   - `student_gen2_coronal.pth`
   - `student_gen2_axial.pth`
4. Click **Create** to publish the update. The dataset path remains `/kaggle/input/rsna-knee-student-weights/`.

### Step 3: Submit to Competition (Submission 26)
1. Create a submission notebook using [submissions/sub26/sub26.ipynb](file:///d:/Research/RSNA%20Knee%20Challenge/submissions/sub26/sub26.ipynb).
2. Attach:
   - Competition Data: `rsna-knee-abnormality-detection`
   - Your Existing Dataset: `rsna-knee-student-weights` (same dataset as Sub-25)
3. Click **Submit to Competition**.
- The script automatically locates `student_gen2_*.pth` inside `/kaggle/input/rsna-knee-student-weights/`, loads the Gen-2 weights directly, skips training, evaluates test cases with $1.03\times$ safe TTA, and writes `submission.csv` in **under 3 minutes** with zero risk of timeout.

