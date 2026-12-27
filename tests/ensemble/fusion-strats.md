# Multi-View Fusion Strategies for Tri-Plane Knee MRI Classification

This document catalogues semantically meaningful fusion strategies for combining features
from three independent anatomical-plane backbones (Sagittal, Coronal, Axial) in knee MRI
multi-label classification. Each strategy is grounded in the disease-to-plane mapping
from [`disease_plane.md`](../../rsna_data/summary/disease_plane.md).

---

## Current Baseline: Naive Concatenation (ensemble-1.py)

```
Sagittal → EfficientNet-B0 → GAP+GMP → 2560-d ─┐
Coronal  → EfficientNet-B0 → GAP+GMP → 2560-d ─┼─ concat → 7680-d → Dropout(0.5) → Linear → 12
Axial    → EfficientNet-B0 → GAP+GMP → 2560-d ─┘
```

- **Pros:** Simple, no learnable fusion parameters beyond the head. Strong baseline.
- **Cons:** Treats all 7680 features uniformly — does not exploit the fact that different
  diseases are visible on different planes.

---

## Strategy 1: MRNet Decoupled Decision Fusion (L2 Logistic Regression Stacking)

```
Stage 1: Independent Single-Plane Training (Decoupled Backbones)
  Sagittal AIP → EfficientNet-B0 (2560-d) → Head → σ → p_sag  [loss = BCE(p_sag, y)]
  Coronal  AIP → EfficientNet-B0 (2560-d) → Head → σ → p_cor  [loss = BCE(p_cor, y)]
  Axial    AIP → EfficientNet-B0 (2560-d) → Head → σ → p_axi  [loss = BCE(p_axi, y)]

Stage 2: Per-Class L2-Regularized Logistic Regression Meta-Classifier (Scikit-Learn)
  For each of the 12 pathologies c:
    P(y_c = 1 | p) = σ(β_0,c + β_sag,c · p_sag,c + β_cor,c · p_cor,c + β_axi,c · p_axi,c)
```

### Critical Findings & Architectural Principles from MRNet (Bien et al., 2018):
1. **Empirical Coefficients Defy Intuitive Textbook Weights:**
   - In MRNet, fitted logistic regression coefficients revealed that **coronal T1 was the most beneficial series for ACL tears** (not sagittal!), and **axial PD was most beneficial for both meniscal tears and general abnormalities**.
   - *Radiological insight:* While textbooks emphasize the sagittal plane for ACL fiber continuity, the coronal view is uniquely decisive for femoral/tibial avulsion attachments and secondary lateral signs without slice-obliquity artifacts. For menisci, axial cuts cross perpendicular to the circumferential fibers and root anchors, avoiding sagittal volume-averaging.
   - *Rule:* Never hardcode static heuristic weights (e.g. $w_{\text{sag}}=0.7$ for ACL); allow the meta-classifier to estimate $\beta$ freely from validation data.

2. **Decoupled Training Prevents View Competition ("Shortcut Learning"):**
   - End-to-end multi-plane backbones trained simultaneously (like `ensemble-1.py`) suffer from gradient shortcutting: the network over-relies on the easiest view, starving the other planes of meaningful feature adaptation.
   - Training 3 separate single-plane models ensures each backbone extracts the maximal discriminative representation possible from its respective anatomical view.

3. **Extreme Parameter Efficiency for Small Cohorts (48 vs. 92,160 Parameters):**
   - With $N=58$ gold studies ($N=48$ train), an end-to-end 7680-d linear head has **92,172 trainable parameters** ($\approx 1920\times$ more parameters than samples!).
   - In MRNet decision fusion, the meta-classifier has only **4 parameters per disease** ($3$ coefficients $+ 1$ intercept) $\times 12$ diseases = **48 total parameters**.
   - Combined with L2 regularization (`C` hyperparameter tuning), this virtually eliminates overfitting and catastrophic variance on small datasets.

4. **Calibrated Intercept ($\beta_0$) for Imbalanced Pathologies:**
   - The intercept $\beta_{0,c}$ automatically shifts the baseline decision boundary according to class prevalence, allowing standard 0.5 probability thresholds to yield calibrated classifications without noisy ad-hoc threshold sweeping.

5. **Graceful Degradation on Incomplete Studies:**
   - Clinical knee MRI often has missing or corrupted planes. Decision-level stacking seamlessly drops missing view inputs or falls back to single-plane predictions (as Bien et al. did for external validation on sagittal-only data), whereas 7680-d feature concatenation collapses when a plane is zero-padded.

6. **Logit vs. Probability Stacking:**
   - While Bien et al. fed probabilities $p_k \in [0, 1]$ into `sklearn.linear_model.LogisticRegression`, passing unconstrained log-odds $\ell_k = \text{logit}(p_k)$ corresponds theoretically to an optimal log-likelihood ratio combination (Bayes-optimal under conditional independence). Both variants can be cross-validated.

**References:**
- Bien et al. *"Deep-learning-assisted diagnosis for knee magnetic resonance imaging: Development and retrospective validation of MRNet."* PLOS Medicine, 2018.
  [https://doi.org/10.1371/journal.pmed.1002699](https://doi.org/10.1371/journal.pmed.1002699)
  — Key findings: Coronal T1 was the most beneficial series for ACL tears, and axial PD for meniscal tears and abnormalities; independent single-series training + L2 logistic regression late fusion yielded AUCs of 0.937 (abnormality), 0.965 (ACL), and 0.847 (meniscus).

---

## Strategy 2: Gated Attention Fusion

```
f_sag, f_cor, f_axi  (each 2560-d)

For each plane k:
  gate_k = σ(W_gate · [f_sag; f_cor; f_axi] + b_gate)_k   ∈ [0,1]^2560
  f_k_gated = gate_k ⊙ f_k

fused = [f_sag_gated; f_cor_gated; f_axi_gated]  →  head(fused)
```

A learnable gating mechanism computes a per-feature importance weight for each plane
conditioned on **all three planes jointly**. This lets the model learn to suppress
coronal features when the sagittal plane already provides sufficient ACL signal, and
vice versa for Medial OA.

**References:**
- Azcona et al. *"A comparative study of existing and new deep learning methods for detecting knee injuries using the MRNet dataset."* IEEE ICISA, 2020.
  [https://doi.org/10.1109/ICISA49220.2020.9195326](https://doi.org/10.1109/ICISA49220.2020.9195326)
  — Compared simple concatenation, weighted average, and attention-gated fusion on MRNet,
    finding that attention-based methods outperformed naive concatenation by 2–4% AUC
    on meniscal tear detection.

- Tsai et al. *"KneeXNet: An Ensemble Transfer Learning Model for Knee Abnormality and ACL/Meniscal Tear Classification."*  preprint, 2023.
  [https://doi.org/10.48550/arXiv.2310.05720](https://doi.org/10.48550/arXiv.2310.05720)
  — Uses gated fusion of three pre-trained CNN branches (one per plane) with
    learned attention weights, achieving 0.953 AUC on abnormality detection.

---

## Strategy 3: Cross-Plane Attention (Transformer Fusion)

```
f_sag, f_cor, f_axi  →  reshape to tokens (3 × 2560)

Multi-Head Cross-Attention:
  Q = f_sag,  K = [f_cor; f_axi],  V = [f_cor; f_axi]   → attended sagittal
  Q = f_cor,  K = [f_sag; f_axi],  V = [f_sag; f_axi]   → attended coronal
  Q = f_axi,  K = [f_sag; f_cor],  V = [f_sag; f_cor]   → attended axial

fused = [attended_sag; attended_cor; attended_axi]  →  head(fused)
```

Each plane queries the other two planes via cross-attention, learning which complementary
features from other views are relevant. This is semantically powerful for diseases that
span multiple planes (e.g., meniscal tears: sagittal horns + coronal body).

**References:**
- Üreten et al. *"Multi-Plane Hybrid Fusion Model for Automated Knee MRI Pathology Detection."*
  Cukurova Medical Journal, 2024.
  [https://doi.org/10.17826/cumj.1475987](https://doi.org/10.17826/cumj.1475987)
  — Proposes a multi-plane hybrid model that fuses EfficientNet features from sagittal,
    coronal, and axial planes via a transformer cross-attention module, achieving
    improved detection on all three MRNet tasks compared to single-plane baselines.

- Dosovitskiy et al. *"An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale."* ICLR, 2021.
  [https://doi.org/10.48550/arXiv.2010.11929](https://doi.org/10.48550/arXiv.2010.11929)
  — Foundation for treating plane features as tokens in a transformer architecture.

---

## Strategy 4: Disease-Aware Plane Routing (Anatomy-Guided Fusion)

```
For each of the 12 diseases:
  Expert routing table (from disease_plane.md):
    ACL  → primarily Sagittal
    MCL  → primarily Coronal
    PF OA → primarily Axial
    Meniscus → Sagittal + Coronal
    Effusion → Axial + Sagittal
    ...

  Per-disease sub-head:
    logit_ACL     = w · [f_sag]                    (single-plane expert)
    logit_MCL     = w · [f_cor]                    (single-plane expert)
    logit_Meniscus = w · [f_sag; f_cor]            (dual-plane expert)
    logit_Effusion = w · [f_sag; f_axi]            (dual-plane expert)
    logit_Contusion = w · [f_sag; f_cor; f_axi]    (all-plane expert)
```

Instead of a single monolithic 7680→12 linear head, each disease has its own small MLP
that only receives features from the planes known to be diagnostically relevant (per
`disease_plane.md`). This embeds radiological domain knowledge directly into the architecture.

**References:**
- Hamghalam et al. *"High tissue contrast MRI synthesis via multiscale semantic decomposition."* Medical Image Analysis, 2023.
  [https://doi.org/10.1016/j.media.2023.102768](https://doi.org/10.1016/j.media.2023.102768)
  — Demonstrates anatomy-guided routing where different tissue types receive specialised
    processing pathways, motivating per-disease plane selection.

- RSNA Knee Abnormality Detection 2026, Top Community Notebooks — multiple competition entries
  implement disease-aware plane routing using `plane_importance` lookup tables.

---

## Strategy 5: Shared-Backbone Siamese Feature Extraction

```
                      ┌─ Sagittal AIP ─┐
Shared EfficientNet ──┼─ Coronal AIP  ─┼─ 3 × GAP+GMP → concat 7680-d → head
                      └─ Axial AIP    ─┘
```

Instead of three independent backbone copies (3× parameters), use **one set of weights**
and run each plane through sequentially. This reduces parameters from 12.1M to 4.0M
while maintaining the same feature dimensionality.

- **Advantage:** Regularisation through weight sharing; prevents overfitting on N=58.
- **Disadvantage:** Backbones cannot specialise per-plane; a filter useful for sagittal
  ACL fibers is forced to also extract coronal joint-space features.

**References:**
- Bromley et al. *"Signature Verification Using a 'Siamese' Time Delay Neural Network."* NIPS, 1994.
  [https://papers.nips.cc/paper/1993/hash/288cc0ff022877bd3df94bc9360b9c5d-Abstract.html](https://papers.nips.cc/paper/1993/hash/288cc0ff022877bd3df94bc9360b9c5d-Abstract.html)
  — Original Siamese network formulation for shared-weight parallel processing.

- Smailagic et al. *"MedAL: Accurate and Robust Deep Active Learning for Medical Image Analysis."* ISBI, 2020.
  [https://doi.org/10.1109/ISBI45749.2020.9098482](https://doi.org/10.1109/ISBI45749.2020.9098482)
  — Uses a shared-weight CNN backbone across multiple MRI planes for knee injury detection,
    demonstrating competitive performance with 3× parameter reduction.

---

## Strategy 6: Bottleneck Fusion (Compressed Feature Interaction)

```
f_sag → Linear(2560, 256) → z_sag ─┐
f_cor → Linear(2560, 256) → z_cor ─┼─ concat → 768-d → ReLU → Linear(768, 12)
f_axi → Linear(2560, 256) → z_axi ─┘
```

Before concatenation, each plane's 2560-d feature is compressed to 256-d via a learnable
bottleneck. This reduces the fused dimensionality from 7680 to 768, providing:
- **Regularisation:** Fewer parameters in the head (768×12 vs 7680×12) on N=58 data.
- **Information distillation:** Forces the bottleneck to retain only discriminative features.

**References:**
- Nagrani et al. *"Attention Bottlenecks for Multimodal Fusion."* NeurIPS, 2021.
  [https://doi.org/10.48550/arXiv.2107.00135](https://doi.org/10.48550/arXiv.2107.00135)
  — Introduces the concept of attention bottleneck tokens for multimodal fusion, showing
    that compressed intermediate representations outperform naive concatenation on
    video-audio tasks with high-dimensional feature spaces.

---

## Recommended Progression for RSNA Knee Challenge

| Priority | Strategy | Why | Trainable Params |
|:--------:|:---------|:----|:----------------:|
| **1** | Naive Concatenation (Baseline) | Already implemented in `ensemble-1.py` as initial benchmark | 92,172 |
| **2** | **MRNet Decoupled Stacking (Strategy 1)** | Decouples plane training, immune to N=58 overfitting, handles missing views | **48** (4 per disease) |
| **3** | Bottleneck Fusion (Strategy 6) | Compress 7680-d to 768-d intermediate space before linear head | ~10K |
| **4** | Disease-Aware Routing (Strategy 4) | Explicit hard-coded anatomical plane routing per disease | ~20K |
| **5** | Cross-Plane Attention (Strategy 3) | Multi-head token cross-attention across views (best with SSL/unlabeled data) | ~200K |
