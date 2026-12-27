# CONTEXT — RSNA Knee Abnormality Detection
_Last updated: 2026-08-28. Regenerate on request when facts/decisions change — this file is not auto-synced to Project files (read-only mount); re-upload manually after edits._

## Competition core facts (source: RSNA.md, Rules.md, Host Clarifications)
- Task: multi-label, 12 binary knee pathologies per study, from MRI. Metric: macro ROC-AUC (mean of 12 per-label AUCs).
- Data: 4,407 train studies / 24,371 series / ~820K DICOM files / 569.76 GB. Public test = 3 studies. Private test ≈ 1,300 studies.
- **Labels: only 58/4407 (1.32%) studies have human ground truth (336 series, ~10,315 slices).** Remaining 4,349 have a report only, no labels (NaN, not negative). Labels are all-12-or-none (no partial labeling).
- **Test set is image-only:** Reports are **NOT** available in the hidden test set (`test.csv` contains only `StudyInstanceUID`). Models must perform pure vision inference at test time.
- **Reports in train:** 4,407 train reports across 9 languages (en 1736, es 682, tr 546, hr 406, el 321, de 262, bg 220, nl 153, fr 81).
- **External LLM & API Rules (Host Confirmed):** Per Section 2.6.b (External Data and Tools), using commercial/hosted LLMs (OpenAI, Claude, Gemini, etc.) and external APIs to process competition text/extract weak labels is **explicitly permitted** and does **not** constitute prohibited private sharing, provided tools are reasonably accessible and of minimal cost.
- Series/study: Full Train mean 5.53 (median 5, range 3–14); Gold subset mean 5.79 (median 5, range 4–9).
- Planes breakdown (both Train & Gold): Sagittal 40.5%, Coronal 35.4%, Axial 24.1%. All 58 gold studies have all 3 planes.
- `Fluid_Sensitive` and `Fat_Suppression` are perfectly collinear (57.1% fluid-sensitive in gold; 57.5% in train).
- Sagittal fluid-sensitive series exist for 94.2% of train studies and 94.8% of gold studies.
- DICOM: 86 allowlisted tags only; mixed transfer syntax (uncompressed, JPEG Lossless, JPEG2000, Implicit VR) — **pylibjpeg plugins required** or pixel_array decode silently fails on a subset.
- No `PatientID` field → patient-level leakage across studies cannot be detected/prevented (study is the unit of evaluation).
- Setup & Execution: Solo competitor, Kaggle-only compute environment (T4 x 2, 9h limit, no internet at scoring submission).
- Prizes: $77K total (main $9K→$5K×10 top-10; efficiency $7K/$6K/$5K).
- Timeline: entry/merge Oct 15 2026; final submission Oct 22 2026; winners' reqs Nov 5 2026.

## Efficiency Track Formal Metric Policy (Track & Compute for Every Inference Run)
Per Competition Rules Section 1.5, the Efficiency Score balances model quality against scoring latency over the hidden test set (~1,300 studies, maximum 9 hours / 32,400 seconds runtime limit):

$$\text{Efficiency Score} = \frac{\text{Macro ROC-AUC}}{\text{Benchmark AUC} - \text{Max AUC}} + \frac{\text{RuntimeSeconds}}{32400}$$

- **Objective:** **Minimize** this combined score.
- **Inference Latency Target:** Every inference pipeline must log `RuntimeSeconds` and project total test runtime ($T_{\text{test}} \approx T_{\text{val}} \times \frac{1300}{N_{\text{val}}}$) and efficiency score against our baseline reference.

## Community benchmarks (source: kaggle_approach.md — full detail there)
| | Approach A (barun2104) | Approach B (jirkaborovec) | Ours (Test 1) |
|---|---|---|---|
| Backbone | ResNet-34, fully fine-tuned, 21.4M params | EfficientNet-B0, **frozen**, 343K trainable | Frozen Multilingual MPNet + Logistic Head |
| Modality | MRI | MRI | Text Reports |
| Series use | ALL concatenated → resample to 24 | ONE selected (sagittal+fluid-sensitive fallback chain) | N/A (Text-only) |
| Weak labels | LLM pseudo-labels (undocumented method, CC BY-NC-SA dataset) | Keyword+negation matcher (EN full, DE/ES partial, **no** TR/HR/EL/BG/FR/NL) | N/A (Ground truth ceiling check) |
| Validation | Single fold-0, 12 val studies | Full 5-fold OOF, all 58 studies | Full 5-fold OOF, all 58 studies |
| Result | Val AUC ≈0.605–0.609 (overfit — train loss 0.72→0.086, val loss flat) | **Pooled OOF AUC = 0.5359** (near chance, honest benchmark) | **Pooled OOF AUC = 0.5007** (generic embeddings lack clinical signal) |
| Test-time text | Not addressed | Explicitly excluded — asserts train.csv-only | Training-time weak labeling only |

## Resolved Questions & Strategic Decisions
1. **Test-time text availability:** RESOLVED. Reports do NOT exist in the test set. Models must take pure MRI inputs at inference.
2. **External LLM / API usage:** RESOLVED. Permitted under Section 2.6.b. Submitting training reports to external APIs/LLMs to extract labels is allowed and not private sharing.
3. **Dataset licenses:** RESOLVED. Ignore third-party licensing constraints (we generate our own audited multilingual weak labels and/or use Kaggle datasets directly).
4. **Competitor setup & Tracks:** Solo, Kaggle-only compute. Presenting and developing both tracks (Main Leaderboard + Efficiency Track).
5. **Why build a weak-labeler if the test set has no text?**
   - *Rationale:* Training a vision model directly on only 58 labeled MRI studies leads to severe overfitting (21M params on 58 samples). By building a high-precision multilingual text labeler, we extract ground-truth proxy labels for all 4,349 unlabeled training studies across all 9 languages. This scales our vision training set from 58 to 4,407 studies (76x expansion), enabling robust pretraining/pseudo-label training. At test time, the text model is discarded, and the vision model predicts labels purely from MRI scans.
6. **Multi-series fusion vs. Single-series selection — How we validate:**
   - *Validation Protocol:* Multilabel-stratified 5-fold OOF cross-validation evaluated strictly on the 58 gold human-annotated studies.
   - *Direct Comparison:* Compare identical frozen/lightweight backbones (e.g. EfficientNet-B0 with Attention-MIL) under:
     a) Single-series selection (Sagittal fluid-sensitive fallback chain),
     b) Concatenated multi-series uniform sampling (Approach A style),
     c) Plane-specific multi-branch fusion (Sagittal + Coronal + Axial features pooled).
   - *Metric:* Out-of-fold Macro ROC-AUC across the 12 classes on gold studies + Efficiency Score.
7. **Series-Level Label Attribution Policy (Option B: Clinical Plane Mapping):**
   - *Sagittal Series:* `ACL`, `Medial Meniscus`, `Lateral Meniscus`, `Effusion`
   - *Coronal Series:* `MCL`, `Medial OA`, `Lateral OA`, `Fracture`
   - *Axial Series:* `PF OA`, `Synovitis`, `Baker's`, `Contusion`
8. **No geometric sagittal flip:** Preserve laterality (sagittal flip swaps medial/lateral labels).

## Approaches Roadmap (Main & Efficiency)
- **Track 1 (Main Leaderboard / High Capacity):**
  - Robust Multilingual Weak-Labeling: LLM API + Multilingual Embeddings on all 4,349 reports.
  - Multi-Plane 2.5D / 3D Vision Encoders (Sagittal + Coronal + Axial branches) with Attention-MIL pooling.
  - Two-stage training: Stage 1 pretrain on 4,349 weak-labeled studies with confidence weighting; Stage 2 fine-tune on 58 gold studies.
- **Track 2 (Efficiency Track / Ultra-fast inference):**
  - Single selected series (Sagittal fluid-sensitive) with frozen EfficientNet-B0 + Gated Attention-MIL head (~343K params).
  - Train on weak labels + gold studies; optimize inference loop (FP16, zero redundant DICOM reads) to minimize `RuntimeSeconds` and maximize the Efficiency Score.
