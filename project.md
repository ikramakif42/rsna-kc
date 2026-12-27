# RSNA Knee Abnormality Detection

- **Task:** study-level multi-label classification of 12 knee abnormalities.
- **Classes:** ACL, MCL, Medial Meniscus, Lateral Meniscus, Medial OA, Lateral OA, PF OA, Effusion, Synovitis, Baker's, Contusion, Fracture.
- **Data:** 4,407 train studies / 24,371 series / 819,640 files / 569.76 GB; private test ≈1,300 studies.
- **Labels:** only 58 (1.32%) train studies are labeled (336 series, ~10,315 slices); 50/58 have multiple positives.
- **Reports:** free text, 9 detected languages; every study has one.
- **DICOMs:** `train_series/<Study>/<Series>/<SOP>.dcm`; 86 allowed tags; mixed transfer syntaxes.
- **Series metadata:** Anatomical_Plane (Sagittal/Coronal/Axial), Fluid_Sensitive, Fat_Suppression (100% collinear).
- **Evaluation:** macro-averaged ROC AUC & Efficiency Score; Kaggle code competition, ≤9 h, no internet at inference.

## Repo layout

```
project.md                           # high-level project summary
CONTEXT.md                           # comprehensive facts, benchmark references, strategic decisions
todos.md                             # experiment backlog, test results & task queue
rsna_data/
├── explore.py                       # exploration / report generation
├── summary/report.md                # comprehensive initial report
├── summary/report_2.md              # concise executive report + gold cohort profiling
├── summary/summary.json             # machine-readable stats
├── summary/gold_series_metadata.csv # isolated metadata for 336 gold series with Option B mapping
└── summary/*.csv, *.png             # tables and plots
tests/
├── test1/                           # Test 1: Text-only sentence embedding baseline (OOF AUC 0.5007)
└── test2/                           # Test 2: Multilingual LLM structured weak-labeling & gold audit
```
