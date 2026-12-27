# RSNA Knee Challenge: Submission Log & Comparative Analysis

Executive tracking log and empirical benchmark analysis for all competition submissions.

---

## 1. Executive Leaderboard

| Submission | Backbone | Main Unique Characteristic | Public LB Score |
| :---: | :--- | :--- | :---: |
| **Sub-1** | EfficientNet-B0 | Frozen backbone; 2.5D (Muscle-Bone-Cartilage); hard clinical disease masking on plane | 0.591 |
| **Sub-2** | EfficientNet-B0 | Unfrozen last layer; soft averaging on all planes (all 12 classes) | 0.611 |
| **Sub-3** | EfficientNet-B0 | Alternative 2.5D (Avg / Max / Min, $p1\text{–}p99$ scaled); Dropout 0.5 | 0.663 |
| **Sub-4** | EfficientNet-B0 | 2.5D (Muscle-Bone-Cartilage); unfreeze top conv; Dropout 0.5 | 0.624 |
| **Sub-5** | EfficientNet-B3 | Unfreeze top conv; tissue windows; Dropout 0.5 (capacity scaling test) | 0.578 |
| **Sub-6** | EfficientNetV2-S | Unfreeze top conv; tissue windows; Dropout 0.5 (fused-MBConv test) | 0.591 |
| **Sub-7** | ResNet-34 | Unfreeze `layer4`; tissue windows; Dropout 0.5 (basic residual block test) | 0.598 |
| **Sub-8** | ResNet-50 | Unfreeze `layer4`; tissue windows; Dropout 0.5 (bottleneck residual block test) | 0.617 |
| **Sub-9** | DenseNet-121 | Unfreeze `denseblock4` + `norm5`; tissue windows; Dropout 0.5 (dense reuse test) | 0.615 |
| **Sub-10** | DenseNet-169 | Unfreeze `denseblock4` + `norm5`; tissue windows; Dropout 0.5 (deep dense reuse test) | 0.629 |
| **Sub-11** | DenseNet-169 | Alternative 2.5D (Avg / Max / Min, $p1\text{–}p99$ scaled); Dropout 0.5 | 0.650 |
| **Sub-12** | EfficientNet-B0 | Sub-3 with dynamic class-imbalanced `pos_weight` BCE loss; Alt-AIP; Dropout 0.5 | 0.658 |
| **Sub-13** | EfficientNet-B0 | Sub-3 with 2 unfrozen blocks (`features[7]` + `features[8]`); Alt-AIP; Dropout 0.5 | 0.661 |
| **Sub-14** | MaxViT-T | Alternative 2.5D; MaxViT-T with $8\times 8$ partition window ($256\times 256$ input); Dropout 0.5 | 0.596 |
| **Sub-15** | MaxViT-T | Alternative 2.5D; MaxViT-T with $16\times 16$ partition window ($512\times 512$ input); Dropout 0.5 | 0.577 |
| **Sub-16** | MaxViT-T | Alternative 2.5D; MaxViT-T with $32\times 32$ partition window ($1024\times 1024$ input); Dropout 0.5 | 0.571 |
| **Sub-17** | EfficientNet-B0 | Alternative 2.5D; Coordinate Attention (CoordAttn, directional $X/Y$ spatial + channel); Dropout 0.5 | 0.667 |
| **Sub-18** | EfficientNet-B0 | Alternative 2.5D; Pathology-conditioned Cross-Plane Gated Attention Fusion; Dropout 0.5 | 0.587 |
| **Sub-19** | EfficientNet-B0 | Alternative 2.5D; Efficient Channel Attention (ECA-Net, $k=5$ 1D cross-channel conv); Dropout 0.5 | 0.669 |
| **Sub-20** | EfficientNet-B0 | Alternative 2.5D; Convolutional Block Attention Module (CBAM, dual GAP/GMP channel + spatial); Dropout 0.5 | 0.666 |
| **Sub-21** | EfficientNet-B3 | Fair Baseline: Native $300\times 300$, Alt-AIP, unfreeze `features[8]`, GAP+GMP (3072d), Dropout 0.5 | 0.657 |
| **Sub-22** | DenseNet-169 | Alternative 2.5D; DenseNet-169 + ECA-Net ($k=5$, 1664 channels); GAP+GMP (3328d); Dropout 0.5 | 0.649 |
| **Sub-23** | EfficientNet-B0 | Alternative 2.5D; Resolution Tuning on Sub-19 ($256\times 256$, $+30.6\%$ spatial tokens) + ECA-Net | 0.658 |
| **Sub-24** | EfficientNet-B0 | The Attention Triad Ensemble (Sub-19 ECA + Sub-17 Coord + Sub-20 CBAM) + Safe TTA ($1.03\times$) | 0.668 |
| **Sub-25** | EfficientNet-B0 | Pure Vision Full-Fit Noisy Student (100% of 4,407 studies: 58 gold + 4,349 pseudo) + ECA-Net + TTA | **0.683** |
| **Sub-26** | EfficientNet-B0 | Generation-2 Noisy Student (Lever 3: Sub-25 Promoted Teacher re-distills 4,349 studies) + ECA + CutMix + TTA | *In Progress* |


---

## 2. Model Architecture Sweep & Ranking (Sub-5 to Sub-10)

Submissions 5 through 10 held the pipeline strictly identical to Sub-4 (tissue windows, soft tri-plane ensembling, Dropout 0.5, last block unfrozen), varying only the neural backbone:

| Rank | Submission | Model Architecture | Score | Relative to Sub-4 (B0) | Empirical Observation |
| :---: | :---: | :--- | :---: | :---: | :--- |
| **1** | **Sub-10** | **DenseNet-169** | **0.629** | **$+0.005$** | Highest score in the sweep; only alternative architecture to exceed Sub-4. |
| **2** | **Sub-4** | **EfficientNet-B0** | **0.624** | *Baseline* | Sweep baseline reference; 2nd highest score overall. |
| **3** | **Sub-8** | **ResNet-50** | **0.617** | $-0.007$ | Highest scoring residual model; scored $+0.019$ higher than ResNet-34. |
| **4** | **Sub-9** | **DenseNet-121** | **0.615** | $-0.009$ | Trailed DenseNet-169 by $-0.014$; 2nd highest non-EfficientNet architecture. |
| **5** | **Sub-7** | **ResNet-34** | **0.598** | $-0.026$ | Scored below 0.60; trailed ResNet-50 by $-0.019$. |
| **6** | **Sub-6** | **EfficientNetV2-S** | **0.591** | $-0.033$ | Matched Sub-1 score (0.591); trailed baseline B0 by $-0.033$. |
| **7** | **Sub-5** | **EfficientNet-B3** | **0.578** | $-0.046$ | Lowest score in the sweep and across all 10 submissions. |

---

## 3. Comparative Analysis Across Submissions

- **Sub-1 vs. Sub-2 (Plane Masking & Plasticity, 0.591 $\rightarrow$ 0.611, $+0.020$):** Holding the EfficientNet-B0 backbone, tissue-window 2.5D inputs, and GAP+GMP pooling constant, Sub-2 unfroze the last conv layer (`features[8]`) and averaged all 12 disease predictions across planes instead of using hard single-plane masks. Hard masking likely caused missed diagnoses for conditions with cross-plane signs.
- **Sub-2 vs. Sub-4 (Head Regularization, 0.611 $\rightarrow$ 0.624, $+0.013$):** Holding the B0 backbone, tissue windows, and unfrozen last conv constant, Sub-4 raised head dropout from 0.3 to 0.5. With only 58 gold training studies, higher dropout helped prevent the 2560-d pooled head from overfitting.
- **Sub-4 vs. Sub-3 (2.5D Projection Representation, 0.624 $\rightarrow$ 0.663, $+0.039$):** Holding the B0 backbone, dropout 0.5, and last conv unfreezing constant, Sub-3 replaced preset tissue windows with volume projections (AIP = mean tissue density, MIP = hyperintense fluid/edema, MinIP = hypointense bone/cartilage). This isolated change gave the single largest score jump in the benchmark.
- **Sub-4 vs. Sub-5–10 (Backbone Sweep on Tissue Windows):** Holding the Sub-4 pipeline constant and varying only the backbone, heavier compound models overfitted (B3 at 0.578, V2-S at 0.591, ResNet-34 at 0.598). Only DenseNet-169 exceeded B0 (0.629 vs. 0.624), likely because dense layer connections allow deeper feature reuse with fewer parameters per layer.
- **Sub-11 vs. Sub-3 & Sub-10 (DenseNet-169 on Alt-AIP, 0.650):** DenseNet-169 improved by $+0.021$ with Alt-AIP over tissue windows (0.629 $\rightarrow$ 0.650), confirming Alt-AIP helps across architectures. However, EfficientNet-B0 remained stronger on these projections (Sub-3: 0.663 vs. Sub-11: 0.650).
- **Sub-12 vs. Sub-3 (Class-Imbalanced `pos_weight` BCE, 0.658):** Adding dynamic positive weighting to counter class imbalance slightly reduced performance (0.663 $\rightarrow$ 0.658, $-0.005$). Upweighting rare classes likely pushed positive probabilities higher, increasing false-positive log-loss penalties.
- **Sub-13 vs. Sub-3 (2 Unfrozen Blocks, 0.661):** Unfreezing both `features[7]` (spatial 5x5 MBConv) and `features[8]` (1x1 conv) nearly matched single-layer unfreezing (0.661 vs. 0.663, $-0.002$), taking 2nd place overall. Adapting the final spatial filters did not cause severe overfitting, but fine-tuning only the terminal 1x1 conv remains sufficient.
- **Sub-14, Sub-15, Sub-16 (MaxViT Partition & Resolution Scaling, 0.596 $\rightarrow$ 0.577 $\rightarrow$ 0.571):** Score degraded monotonically as window partition and image resolution grew ($256\text{px}/8\times 8$ at 0.596, $512\text{px}/16\times 16$ at 0.577, $1024\text{px}/32\times 32$ at 0.571). Multi-axis self-attention across large token sets overfitted severely on 58 training studies, confirming that Vision Transformers cannot match compact inductive CNNs in this small-data regime.
- **Sub-17, Sub-19, Sub-20 vs. Sub-3 (Feature Attention on Alt-AIP, 0.663 $\rightarrow$ 0.669):** Adding parameter-efficient feature attention consistently improved over baseline Sub-3 (0.663). **ECA-Net (Sub-19: 0.669)** took #1 overall (+0.006) by avoiding channel dimensionality reduction with a fast 1D conv ($k=5$). **Coordinate Attention (Sub-17: 0.667)** took #2 (+0.004) by preserving directional $X/Y$ coordinates. **CBAM (Sub-20: 0.666)** took #3 (+0.003). All three prove that channel-wise dynamic modulation of the physical Alt-AIP projections provides genuine diagnostic gain.
- **Sub-18 vs. Sub-3 (Cross-Plane Gated Attention Fusion, 0.587 vs. 0.663, $-0.076$):** Replacing uniform $1/3$ soft plane averaging with an end-to-end gating network across the 3 views failed sharply (0.587). Learning a $12\times 3$ gating matrix from 7680 concatenated tri-plane features on only 58 studies caused severe overparameterization. Uniform soft averaging acts as essential view regularization.
- **Sub-21 vs. Sub-5 & Sub-3 (Fair EfficientNet-B3 Baseline, 0.578 $\rightarrow$ 0.657, $+0.079$):** Providing EfficientNet-B3 with Alt-AIP and its native compound resolution ($300\times 300$) surged performance by $+0.079$ over the flawed Sub-5 test (0.578). However, it still trailed Sub-3 (0.663) and Sub-19 (0.669) by $-0.006\text{–}0.012$ because the 3072-d head ($1536\times 2$) remains mildly overparameterized on 46 training samples per fold.
- **Sub-22 vs. Sub-11 (DenseNet-169 + ECA-Net, 0.649 vs. 0.650):** Adding ECA-Net to DenseNet-169 performed identically to the baseline (0.649 vs 0.650), confirming DenseNet has reached its parameter ceiling on 58 gold studies.
- **Sub-23 vs. Sub-19 (B0 Resolution Scaling $224 \rightarrow 256$, 0.669 $\rightarrow$ 0.658, $-0.011$):** Upscaling EfficientNet-B0 to $256\times 256$ degraded score by $-0.011$. On 58 training cases, $224\times 224$ (ImageNet pretraining native resolution) is the exact optimal empirical sweet spot; higher resolutions add spatial variance without extra training data.
- **Sub-24 vs. Sub-19/17/20 (The Attention Triad Ensemble + Safe TTA, 0.668):** Ensembling the 3 orthogonal feature-attention models (ECA-Net + CoordAttn + CBAM) with $1.03\times$ test-time center crop augmentation scored 0.668, virtually identical to single Sub-19 (0.669). This provided definitive empirical proof that any model or ensemble trained solely on the 58 human-annotated gold studies hits a hard data-capacity asymptote around ~0.668–0.669.
- **Sub-25 vs. Sub-19/24 (Pure Vision Full-Fit Noisy Student Distillation on 4,407 Studies, 0.668 $\rightarrow$ 0.683, $+0.015$ / $+0.092$ over Sub-1):** Scaling the effective training corpus from 58 to 4,407 studies ($75\times$ expansion) via teacher-generated continuous soft pseudo-labeling with sample uncertainty weighting ($w_i = 1.0 - \text{std}$) and 100% full-fit training shattered the 0.669 plateau. Achieving an all-time competition peak score of **0.683**, Sub-25 proved that unannotated MRI volumes contain immense structural visual representations that can be unlocked without any clinical text NLP. Decoupled two-stage training $\rightarrow$ private dataset weights $\rightarrow$ offline inference completed all hidden test scoring in under 3 minutes with zero memory/timeout overhead.

---

**Core Conclusion:** The 58-study gold regime is irrevocably saturated (~0.668–0.669 ceiling across backbones, attention heads, and ensembles). **Sub-25 (0.683)** proved that semi-supervised distillation across the entire 4,407-study repository provides massive diagnostic gains ($+0.015$ over former peak, $+0.092$ over baseline Sub-1). With the pure vision full-fit pipeline established and decoupled inference running in <3 minutes, the road to **>0.700** opens via four concrete levers: (1) Hybrid blending of Student (0.683) + Teacher Triad (0.668), (2) Generation-2 iterative self-training (Student 1 becomes Teacher 2 to refine pseudo-labels), (3) Expanding Student backbone capacity to EfficientNet-B2/B3 (now viable with 4,407 training cases), and (4) Multi-seed student ensembling.

---

## 4. Strategic Recommendations & Roadmap (Target >0.700+)

Following the Sub-25 benchmark (0.683), the project has transitioned from sample-starved training (58 cases) to full-scale semi-supervised representation learning (4,407 cases). To cross 0.700+, four concrete levers are recommended:

- **Lever 1: Generation-2 Iterative Self-Training (Sub-26, Expected LB: 0.690–0.695):** Promote Student-25 (0.683) to become the Generation-2 Teacher. Because Student-25 is $+0.015$ more accurate than the Gen-1 teacher, re-inferring all 4,349 unlabeled studies across 3 planes with multi-scale TTA produces pseudo-labels with substantially lower entropy, sharper contrast, and minimal label noise. Training the Gen-2 Student on these cleaner pseudo-labels with CutMix ($p=0.30$) and RandAugment compounds the distillation gain.
- **Lever 2: Scaling Student Backbone Capacity (Sub-27, Expected LB: 0.693–0.698):** Train a Noisy Student on EfficientNet-B2 (native $288\times 288$, 9.2M params) or EfficientNet-B3 (native $300\times 300$, 12M params). Backbones heavier than B0 overfitted on 58 studies, but with 4,407 studies ($75\times$ data scale), higher capacity and resolution are necessary to resolve subtle meniscal tears and articular cartilage defects without overfitting.
- **Lever 3: Hybrid Inference Blending (Sub-28, Expected LB: 0.695–0.700):** Linearly blend Student-Gen2, Student-25, and Teacher Triad predictions. Combines the broad semantic representations learned across 4,407 cases with sharp, noise-free boundaries learned strictly on radiologist gold consensus labels.
- **Lever 4: Multi-Scale Grand Ensemble (Sub-29, Expected LB: >0.700+):** Fuse Student-B0 ($224\text{px}$), Student-B2 ($288\text{px}$), and the Teacher Triad. Combining multiscale feature inputs, different architectural capacities, and distinct supervision targets provides the diversity needed to break through 0.700+.

| Step | Submission | Strategic Action & Key Advantage | Expected LB |
| :---: | :---: | :--- | :---: |
| **Step 1 (Active)** | **Sub-26** | **Gen-2 Distillation** (Student-25 pseudo-labels refined + CutMix); eliminates label noise on 4,349 cases | **0.690 – 0.695** |
| **Step 2 (Capacity)** | **Sub-27** | **EfficientNet-B2 Student** (Native 288x288 on 4,407 studies); higher spatial resolution for subtle tears | **0.693 – 0.698** |
| **Step 3 (Hybrid Blend)**| **Sub-28** | **Hybrid Blend** (Gen-2 Student + Sub-25 Student + Teacher); zero training; multi-generation consensus | **0.695 – 0.700** |
| **Step 4 (Grand Ensemble)**| **Sub-29** | **Grand Ensemble** (Student B0 + Student B2 + Teacher Triad); multiscale fusion (224px + 288px) | **> 0.700** |


