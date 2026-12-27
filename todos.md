# TODOS — RSNA Knee Abnormality Detection
_Last synced: 2026-08-28. Update this file alongside `CONTEXT.md` whenever new experimental results are shared._

---

## Dataset & Gold Profiling Tasks (Completed ✅)
- [x] **Separate Gold-Labeled Series Metadata:** Generated [`rsna_data/summary/gold_series_metadata.csv`](file:///d:/Research/RSNA%20Knee%20Challenge/rsna_data/summary/gold_series_metadata.csv) isolating all 336 series for the 58 gold studies.
- [x] **Gold Subset Statistics & Executive Report:** Generated [`rsna_data/summary/report_2.md`](file:///d:/Research/RSNA%20Knee%20Challenge/rsna_data/summary/report_2.md) detailing gold vs. full train distributions.
- [x] **Option B (Clinical Plane Mapping):** Mapped study-level ground truth to series by anatomical plane (Sagittal $\rightarrow$ ACL/Menisci/Effusion; Coronal $\rightarrow$ MCL/OA/Fracture; Axial $\rightarrow$ PF OA/Baker's/Synovitis/Contusion).
- [x] **Efficiency Metric Policy Formalized:** Integrated competition efficiency score calculation and latency tracking in [`CONTEXT.md`](file:///d:/Research/RSNA%20Knee%20Challenge/CONTEXT.md).

---

## Test 1 Results (Completed ✅)
**Text-only weak-label ceiling check** — Frozen `paraphrase-multilingual-mpnet-base-v2` + L2-normalized mean-pool + Logistic Regression head — 5-fold OOF on 58 gold studies.

| Pathology | Positives (N) | Prevalence (%) | ROC-AUC | PR-AUC | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| ACL | 24 | 41.4 | 0.4694 | 0.3923 | 0.4231 | 0.4583 | 0.4400 |
| MCL | 9 | 15.5 | 0.4649 | 0.1516 | 0.1500 | 0.3333 | 0.2069 |
| Medial Meniscus | 26 | 44.8 | 0.4772 | 0.4270 | 0.3913 | 0.3462 | 0.3673 |
| Lateral Meniscus | 23 | 39.7 | 0.5130 | 0.4028 | 0.4375 | 0.6087 | 0.5091 |
| Medial OA | 15 | 25.9 | 0.4031 | 0.2443 | 0.1429 | 0.0667 | 0.0909 |
| Lateral OA | 11 | 19.0 | 0.5571 | 0.2989 | 0.1875 | 0.2727 | 0.2222 |
| PF OA | 21 | 36.2 | 0.5212 | 0.4159 | 0.3333 | 0.3333 | 0.3333 |
| Effusion | 35 | 60.3 | 0.4658 | 0.5983 | 0.5833 | 0.6000 | 0.5915 |
| Synovitis | 27 | 46.6 | 0.5114 | 0.5889 | 0.5600 | 0.5185 | 0.5385 |
| Baker's | 12 | 20.7 | 0.4529 | 0.1987 | 0.2000 | 0.3333 | 0.2500 |
| Contusion | 19 | 32.8 | 0.6086 | 0.4161 | 0.4737 | 0.4737 | 0.4737 |
| Fracture | 18 | 31.0 | 0.5639 | 0.3802 | 0.4118 | 0.3889 | 0.4000 |
| **MACRO** | — | — | **0.5007** | **0.3762** | — | — | — |

---

## Priority TODO Queue

### 🔴 HIGH — Must complete before any vision training

- [ ] **Test 2: LLM-structured weak-labeling on all 4,349 unlabeled reports**
  - Extract binary labels & confidences across all 9 languages using Gemini Flash (optimized REST batching).
  - Evaluate generated labels against 58 gold studies (Precision, Recall, F1, ROC-AUC audit).
  - Target: per-class precision >0.70 for labels used in downstream vision pretraining.

- [ ] **Test 3: Medical NLP term-matching baseline (multilingual, all 9 languages)**
  - Build a keyword + negation matcher covering all 12 pathologies in EN, ES, TR, HR, EL, DE, BG, NL, FR.
  - Extend dictionary to full 9-language coverage using clinical translation references.
  - Audit against 58 gold studies and compare vs. LLM extraction.

- [ ] **Test 4: Domain-specific text encoder comparison**
  - Compare `microsoft/BiomedBERT-base-uncased-abstract` and `xlm-roberta-large` on 58 gold studies to evaluate whether clinical embeddings outperform generic MPNet embeddings.

### 🟡 MEDIUM — Vision Pipeline & Model Fusion

- [ ] **Test 5: Vision baseline — Frozen EfficientNet-B0, single Sagittal series, Attention-MIL**
  - Pure gold-supervision-only baseline (5-fold OOF, target ~0.5359 AUC).
  - Establish initial RuntimeSeconds benchmark and calculate baseline Efficiency Score.

- [ ] **Test 6: Vision baseline + weak-label pretraining**
  - Stage 1 pretrain on 4,349 LLM pseudo-labeled studies $\rightarrow$ Stage 2 fine-tune on 58 gold studies.
  - Evaluate OOF AUC delta vs. pure gold baseline.

- [ ] **Test 7: Confidence-weighted BCE loss**
  - Weight each pseudo-labeled study's loss contribution by LLM confidence / per-class audited precision.

- [ ] **Test 8: Multi-series fusion vs. single-series selection ablation**
  - Compare under identical capacity: (a) Single Sagittal series, (b) Concatenated multi-series uniform sampling, (c) 3-Plane (Sagittal+Coronal+Axial) multi-branch network.
  - Track both Macro ROC-AUC and Efficiency Score.

### 🟢 LOW — Inference Optimization & Ensembling

- [ ] **Test 9: Self-supervised pretraining on 4,349 unlabeled MRI scans (offline)**
- [ ] **Test 10: Inference latency optimization (FP16/AMP, batch DICOM decode) for Efficiency Prize**

---

## Decisions Locked (do not re-debate)
- Multilabel-stratified 5-fold OOF on 58 gold studies is the canonical evaluation protocol. No single-holdout results trusted.
- No sagittal geometric flip augmentation (laterality is label-relevant).
- Barun2104's CC BY-NC-SA datasets: ignored. We generate our own weak labels.
- Test set has no reports; all text models are training-time-only tools.
- External LLM API use is permitted (Rules §2.6.b confirmed).
- Track and compute Efficiency Score for every vision model evaluation.
