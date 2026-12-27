# 2.5D AIP Benchmark — Analysis & Next Steps

## 1. Experiment Results Summary (`rsna-tests.ipynb`)

### Setup
- **58 gold studies** (multi-label, 12 pathologies)
- **Partitioning:** 9 holdout test + 49 CV (greedy multi-label stratification)
- **5-Fold CV** on CV set
- **Model:** EfficientNet-B0, ImageNet pretrained, single linear head per class
- **Input:** C5 windowing (p33-60 / p60-80 / p80-97), R=Muscle, G=Bone, B=Cartilage/Fluid
- **Training:** AdamW, Cosine Annealing, Early Stopping (patience=4)

### Key Metrics

| Fold | Train | Val | Early Stop Epoch | Best Val AUC (during train) | OOF Macro AUC |
|------|-------|-----|------------------|-----------------------------|---------------|
| 1    | 39    | 10  | 7                | 0.6072                      | 0.6769        |
| 2    | 39    | 10  | 9                | 0.5953                      | 0.6572        |
| 3    | 39    | 10  | 6                | 0.5267                      | 0.4442        |
| 4    | 39    | 10  | 6                | 0.5429                      | 0.5373        |
| 5    | 40    | 9   | 6                | 0.5958                      | 0.7044        |
| **Mean** | — | — | ~6-7          | —                           | **0.5625**    |

**Overall 5-Fold OOF Macro ROC-AUC: 0.5625**

---

## 2. Analysis

### 2.1 Is 0.5625 Good or Bad?

- **Baseline (random):** 0.50
- **This result:** 0.5625 → ~6% above chance
- **Variance is very high:** Folds range from 0.44 to 0.70, indicating the model is not
  learning a consistent signal — it is picking up noise artefacts from specific folds.
- **Fold 3 at 0.44 is below chance.** This is a red flag: the model actively learned the
  wrong direction for certain labels in that fold. This is consistent with training on only
  ~39 samples with 12 binary labels — severe label imbalance per fold.

### 2.2 Root Causes of Poor Performance

| # | Root Cause | Evidence |
|---|------------|----------|
| 1 | **Tiny dataset (~39 train per fold)** | Standard practice requires 100s–1000s of labelled examples for fine-tuning on 12-class multi-label problems. |
| 2 | **High label sparsity** | Many rare pathologies (Fracture, Baker's, Contusion, Synovitis) likely appear in <5 samples per fold. AUC is meaningless for these. |
| 3 | **Extreme fold variance (0.44–0.70)** | With only 9-10 validation samples per fold, a single misclassified rare label swings macro AUC by 5–10 points. |
| 4 | **AIP collapses localised pathology** | ACL tears, meniscus tears, and contusions are spatially localised. Averaging all slices wastes positional signal. |
| 5 | **Single-series input** | Ligaments are best seen on sagittal, OA on coronal, effusion on any plane. One series excludes multi-plane information. |
| 6 | **No class-weighted loss** | BCEWithLogitsLoss applied uniformly. Rare labels dominate gradient noise. |
| 7 | **FS/non-FS mixed without per-class tuning** | C5 windows were set globally; non-FS studies may have different bone/cartilage signal ordering. |

### 2.3 What Did Work

- **Data leakage protocol is correct:** Greedy stratified split, 0% overlap verified.
- **C5 windowing is visually coherent** (verified in config sweep): warm palette, consistent
  muscle/bone/cartilage colour coding across FS and non-FS series.
- **Pipeline is end-to-end functional:** DICOM → AIP → EfficientNet-B0 → per-class sigmoid
  heads → ROC / CM / GradCAM all display inline.

### 2.4 Is the 2.5D AIP Idea Worth Pursuing?

**Verdict: Conditionally yes, but this experiment cannot confirm viability.**

The 58-study gold set is too small for a reliable multi-label benchmark. The OOF AUC of
0.5625 neither confirms nor refutes the representation's utility — it is dominated by
statistical noise from tiny folds. We need either:

1. A narrower hypothesis test (e.g., a single binary label where positive rate is ≥30%).
2. Augmentation of the labelled set via weak supervision on the full ~1200-study RSNA set.

---

## 3. Recommended Next Steps (Prioritised)

### Priority 1 — Single-Label Binary Classifier (Quick Win)

Pick the 2–3 labels with the most positive examples (likely Effusion, Medial OA, ACL).
Train binary classifiers and compare:
- 2.5D AIP C5 (current representation)
- Best single raw slice (central slice of sagittal volume)
- 3-slice stack (first / middle / last, stacked as 3-channel image)

This isolates whether AIP actually helps for any one task before scaling to 12 labels.

### Priority 2 — Ablation: Depth Aggregation Strategies

Keep backbone and split fixed; test:

| Strategy | Description |
|----------|-------------|
| AIP (current) | Per-pixel mean across all slices |
| MIP | Per-pixel maximum (amplifies peak signal for fluid/edema) |
| Central 50% AIP | Mean of middle half of slices (reduces edge-coil noise) |
| Single slice | Central slice only |
| 3-slice stack | First/mid/last concatenated as 3-channel input |

### Priority 3 — Weighted Loss for Label Imbalance

Add `pos_weight` to BCEWithLogitsLoss to up-weight rare positive classes:

```python
pos_freq   = cv_labels.mean(axis=0)                   # shape (12,)
pos_weight = (1 - pos_freq) / (pos_freq + 1e-6)
criterion  = nn.BCEWithLogitsLoss(
    pos_weight=torch.tensor(pos_weight).to(DEVICE)
)
```

Low-effort change; can significantly stabilise gradient updates for rare labels.

### Priority 4 — Per-Class AUC Reporting

The macro AUC hides per-class signal. Log per-class OOF AUC for all 12 labels.
Identify which labels are learnable at 58 studies and drop unlearnable ones from the
training objective to reduce noise.

### Priority 5 — Multi-Series Fusion (Medium-Term)

For each study, preprocess ALL available sagittal series into AIP images and fuse:
- **Early fusion:** 6-channel input (sagittal-FS + sagittal-T1, each as 3 channels).
- **Late fusion:** average sigmoid outputs from series-specific sub-models.

Expected benefit: ligament pathology visible on T2-FS; cartilage grading on PDw/DESS.

### Priority 6 — Weak Supervision on Full Dataset

The full RSNA set contains ~1200+ studies without gold labels:
- **Pseudo-labelling:** train on 58, predict on 1200, threshold at 0.7 confidence.
- **Self-training:** retrain on gold + high-confidence pseudo-labels, iterate.
- **Self-supervised pretraining (SimCLR / MoCo):** pretrain on all AIP images before
  fine-tuning on 58. Removes ImageNet domain gap.

---

## 4. Experiment Tracking (Minimum Logging Per Run)

| Metric | Why |
|--------|-----|
| Per-class OOF AUC (12 values) | Identify which labels drive macro AUC |
| Per-fold macro AUC | Detect instability / fold-specific overfitting |
| Train/val loss curves | Distinguish overfitting vs. underfitting |
| GradCAM qualitative review | Verify model attends to correct anatomy |
| Config name + percentile params | Reproducibility |

---

## 5. Revised Success Criteria

| Criterion | Threshold | Status |
|-----------|-----------|--------|
| OOF macro AUC > 0.60 on ≥3 folds | Feasibility demonstrated | ❌ (2/5 folds) |
| OOF macro AUC > 0.65 on all folds | Consistent learning | ❌ |
| AIP outperforms central-slice baseline on same task | AIP adds value | 🔲 Not tested |
| Per-class AUC > 0.65 for top-3 labels | Clinical viability | 🔲 Not tested |

---

## 6. Technical Decisions to Revisit

| Decision | Current State | Suggested Change |
|----------|---------------|------------------|
| Foreground threshold | `p10` | Try Otsu or `p5` (FS background is larger) |
| Windowing config | C5 non-overlapping thirds | Validate visually on non-FS series specifically |
| Series selection | First FS sagittal | Consider all sagittal series, pick widest z-extent |
| Image size | 224×224 | Try 384×384 for finer anatomical detail |
| Augmentation | HFlip + small affine | Add RandomBrightnessContrast in windowed space |
| Backbone | EfficientNet-B0 | Compare EfficientNet-B3 / ResNet-50 |
| Loss | BCEWithLogitsLoss (uniform) | Add pos_weight for rare labels (Priority 3) |

