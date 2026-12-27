# %% [markdown]
# # Step 1: Text-Only Weak-Label Ceiling Check
# **Competition:** RSNA Knee Abnormality Detection  
# **Task:** 5-Fold Multilabel Out-Of-Fold (OOF) Benchmark on 58 Gold Studies using Frozen Multilingual Sentence Embeddings  
# **Target Environment:** Kaggle (2x T4 GPU / 1x P100 / CPU)
# 
# ### Objectives:
# 1. **Quantify Ceiling Signal:** Measure diagnostic signal in free-text radiology reports across all 9 languages (EN, ES, TR, HR, EL, DE, BG, NL, FR).
# 2. **Audit Baseline for Weak-Labeling:** Serve as the gold-standard precision/recall benchmark for downstream pseudo-labeling.
# 3. **Leak-Free 5-Fold OOF Validation:** Multilabel-stratified cross-validation strictly over the 58 ground-truth human-annotated studies.

# %%
import os
import sys
import gc
import platform
import random
import warnings
from pathlib import Path
from typing import List, Dict, Tuple

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_fscore_support
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import transformers
from transformers import AutoTokenizer, AutoModel

warnings.filterwarnings("ignore")

# %% [markdown]
# ### 1. Environment & Library Version Logging

# %%
print("=" * 70)
print("SYSTEM & LIBRARY ENVIRONMENT")
print("=" * 70)
print(f"Python Version      : {platform.python_version()} ({platform.python_implementation()})")
print(f"OS / Platform       : {platform.system()} {platform.release()} ({platform.machine()})")
print(f"NumPy               : {np.__version__}")
print(f"Pandas              : {pd.__version__}")
print(f"Scikit-Learn        : {sklearn.__version__}")
print(f"PyTorch             : {torch.__version__}")
print(f"Transformers        : {transformers.__version__}")
print(f"CUDA Available      : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"Device Count        : {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"  GPU [{i}]          : {torch.cuda.get_device_name(i)} (Capability: {torch.cuda.get_device_capability(i)})")
print("=" * 70)

# %% [markdown]
# ### 2. Reproducibility Configuration

# %%
SEED = 42

def seed_everything(seed: int = 42):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

seed_everything(SEED)
print(f"✅ Global random seed set to {SEED} (deterministic execution enabled).")

# %% [markdown]
# ### 3. Hardware & Device Selection (T4 x 2 Support)

# %%
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Using compute device: {device}")

# %% [markdown]
# ### 4. Dataset Discovery & Path Resolution

# %%
# Target pathology columns (12 binary classes)
TARGET_COLUMNS = [
    'ACL',
    'MCL',
    'Medial Meniscus',
    'Lateral Meniscus',
    'Medial OA',
    'Lateral OA',
    'PF OA',
    'Effusion',
    'Synovitis',
    "Baker's",
    'Contusion',
    'Fracture'
]

# Candidate paths for Kaggle and Local environments
POSSIBLE_DATA_DIRS = [
    Path("/kaggle/input/competitions/rsna-knee-abnormality-detection"),
    Path("/kaggle/input/rsna-knee-abnormality-detection"),
    Path("/kaggle/input/rsna-knee-challenge"),
    Path("rsna_data"),
    Path("../rsna_data"),
    Path("../../rsna_data"),
    Path(".")
]

data_dir = None
for p in POSSIBLE_DATA_DIRS:
    if (p / "train.csv").exists():
        data_dir = p
        break

if data_dir is None:
    raise FileNotFoundError("Could not find train.csv in any candidate directory!")

print(f"Found competition dataset at: {data_dir.resolve()}")
train_df = pd.read_csv(data_dir / "train.csv")
print(f"Loaded train.csv with shape: {train_df.shape}")

# Filter the 58 gold ground-truth studies
gold_mask = train_df[TARGET_COLUMNS].notna().all(axis=1)
gold_df = train_df[gold_mask].copy().reset_index(drop=True)
unlabeled_df = train_df[~gold_mask].copy().reset_index(drop=True)

print(f"Human ground-truth gold studies : {len(gold_df)} ({len(gold_df)/len(train_df)*100:.2f}%)")
print(f"Unlabeled studies (reports only): {len(unlabeled_df)} ({len(unlabeled_df)/len(train_df)*100:.2f}%)")

# Convert target labels to integer
gold_df[TARGET_COLUMNS] = gold_df[TARGET_COLUMNS].astype(int)

# %% [markdown]
# ### 5. Multilabel Stratified 5-Fold Cross-Validation Split

# %%
def iterative_multilabel_kfold(df: pd.DataFrame, targets: List[str], n_splits: int = 5, seed: int = 42) -> np.ndarray:
    """
    Self-contained iterative multilabel stratified k-fold splitter.
    Ensures balanced label distribution without requiring external fragile packages.
    """
    np.random.seed(seed)
    n_samples = len(df)
    y = df[targets].values.copy()
    n_labels = y.shape[1]
    
    total_positives = y.sum(axis=0)
    target_fold_positives = total_positives / n_splits
    
    fold_assignments = np.full(n_samples, -1, dtype=int)
    fold_positives = np.zeros((n_splits, n_labels), dtype=float)
    fold_sizes = np.zeros(n_splits, dtype=int)
    
    label_rarity = 1.0 / (total_positives + 1e-5)
    sample_scores = y @ label_rarity
    order = np.argsort(-sample_scores)
    
    for idx in order:
        sample_y = y[idx]
        if sample_y.sum() == 0:
            best_fold = np.argmin(fold_sizes)
        else:
            deficits = target_fold_positives - fold_positives
            fold_scores = (deficits * sample_y).sum(axis=1) - (fold_sizes / (n_samples / n_splits))
            best_fold = np.argmax(fold_scores)
            
        fold_assignments[idx] = best_fold
        fold_sizes[best_fold] += 1
        fold_positives[best_fold] += sample_y
        
    return fold_assignments

gold_df['fold'] = iterative_multilabel_kfold(gold_df, TARGET_COLUMNS, n_splits=5, seed=SEED)

print("Fold distribution across the 58 gold studies:")
for f in range(5):
    sub = gold_df[gold_df['fold'] == f]
    pos_counts = sub[TARGET_COLUMNS].sum().to_dict()
    print(f"Fold {f}: N = {len(sub):2d} | Positives: {pos_counts}")

# %% [markdown]
# ### 6. Frozen Multilingual Sentence Embeddings Extraction

# %%
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
FALLBACK_MODEL_NAME = "xlm-roberta-base"

print(f"Loading pretrained multilingual backbone: {MODEL_NAME} ...")
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    text_encoder = AutoModel.from_pretrained(MODEL_NAME)
except Exception as e:
    print(f"Primary model load failed ({e}), loading fallback: {FALLBACK_MODEL_NAME} ...")
    tokenizer = AutoTokenizer.from_pretrained(FALLBACK_MODEL_NAME)
    text_encoder = AutoModel.from_pretrained(FALLBACK_MODEL_NAME)

text_encoder.eval()
text_encoder.to(device)

def mean_pooling(model_output, attention_mask):
    """Mean pooling over token embeddings taking attention mask into account."""
    token_embeddings = model_output[0]
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

def extract_text_embeddings(texts: List[str], batch_size: int = 16) -> np.ndarray:
    """Extract dense L2-normalized sentence embeddings from multilingual text."""
    embeddings = []
    
    for i in range(0, len(texts), batch_size):
        batch_texts = [str(t) if pd.notna(t) and len(str(t).strip()) > 0 else "Normal MRI examination." for t in texts[i:i+batch_size]]
        encoded = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        ).to(device)
        
        with torch.no_grad():
            outputs = text_encoder(**encoded)
            pooled = mean_pooling(outputs, encoded['attention_mask'])
            norm_pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            embeddings.append(norm_pooled.cpu().numpy())
            
    return np.vstack(embeddings)

print("Extracting multilingual embeddings for 58 gold studies...")
gold_embeddings = extract_text_embeddings(gold_df['Report'].tolist(), batch_size=16)
print(f"Extracted feature matrix shape: {gold_embeddings.shape} (N_samples x Embedding_dim)")

# %% [markdown]
# ### 7. 5-Fold Cross-Validation Linear Head (Ceiling Check)

# %%
oof_predictions = np.zeros((len(gold_df), len(TARGET_COLUMNS)), dtype=float)
y_true = gold_df[TARGET_COLUMNS].values

for fold in range(5):
    train_idx = np.where(gold_df['fold'] != fold)[0]
    val_idx = np.where(gold_df['fold'] == fold)[0]
    
    X_train, y_train = gold_embeddings[train_idx], y_true[train_idx]
    X_val, y_val = gold_embeddings[val_idx], y_true[val_idx]
    
    for col_idx, col in enumerate(TARGET_COLUMNS):
        y_train_col = y_train[:, col_idx]
        
        if len(np.unique(y_train_col)) < 2:
            prior = np.mean(y_train_col)
            oof_predictions[val_idx, col_idx] = prior
            continue
            
        clf = LogisticRegression(
            C=1.0,
            penalty='l2',
            solver='lbfgs',
            class_weight='balanced',
            max_iter=1000,
            random_state=SEED
        )
        clf.fit(X_train, y_train_col)
        oof_predictions[val_idx, col_idx] = clf.predict_proba(X_val)[:, 1]

# Save OOF predictions to DataFrame
oof_df = gold_df[['StudyInstanceUID', 'fold']].copy()
for col_idx, col in enumerate(TARGET_COLUMNS):
    oof_df[f"true_{col}"] = y_true[:, col_idx]
    oof_df[f"pred_{col}"] = oof_predictions[:, col_idx]

oof_df.to_csv("oof_text_predictions.csv", index=False)
print("✅ Out-Of-Fold predictions saved to 'oof_text_predictions.csv'")

# %% [markdown]
# ### 8. Comprehensive Evaluation & Metrics Summary

# %%
metrics_records = []

for col_idx, col in enumerate(TARGET_COLUMNS):
    y_t = y_true[:, col_idx]
    y_p = oof_predictions[:, col_idx]
    
    pos_count = int(y_t.sum())
    prevalence = pos_count / len(y_t)
    
    if len(np.unique(y_t)) > 1:
        roc_auc = roc_auc_score(y_t, y_p)
        pr_auc = average_precision_score(y_t, y_p)
    else:
        roc_auc = 0.5
        pr_auc = prevalence
        
    y_pred_bin = (y_p >= 0.5).astype(int)
    prec, rec, f1, _ = precision_recall_fscore_support(y_t, y_pred_bin, average='binary', zero_division=0)
    
    metrics_records.append({
        "Pathology": col,
        "Positives (N)": pos_count,
        "Prevalence (%)": round(prevalence * 100, 1),
        "ROC-AUC": round(roc_auc, 4),
        "PR-AUC": round(pr_auc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1-Score": round(f1, 4)
    })

results_df = pd.DataFrame(metrics_records)
macro_auc = results_df["ROC-AUC"].mean()
macro_pr_auc = results_df["PR-AUC"].mean()

print("\n" + "=" * 90)
print("TEXT-ONLY WEAK-LABEL CEILING CHECK (5-FOLD OOF ON 58 GOLD STUDIES)")
print("=" * 90)
print(results_df.to_string(index=False))
print("-" * 90)
print(f"🎯 MACRO ROC-AUC (Primary Metric) : {macro_auc:.4f}")
print(f"🎯 MACRO PR-AUC                  : {macro_pr_auc:.4f}")
print("=" * 90)

results_df.to_csv("text_ceiling_metrics_summary.csv", index=False)
print("✅ Metrics summary saved to 'text_ceiling_metrics_summary.csv'")

# %% [markdown]
# ### 9. Programmatic Benchmark Comparison

# %%
benchmark_data = [
    {
        "Author": "barun2104",
        "Approach": "2.5D ResNet-34 (24 slices, all series concatenated)",
        "Modality": "MRI",
        "Validation Protocol": "Single Fold-0 (12 studies)",
        "Macro ROC-AUC": 0.6049
    },
    {
        "Author": "jirkaborovec",
        "Approach": "2.5D EfficientNet-B0 (Single Sagittal Fluid-Sensitive)",
        "Modality": "MRI",
        "Validation Protocol": "5-Fold OOF (58 studies)",
        "Macro ROC-AUC": 0.5359
    },
    {
        "Author": "Ours (Test 1)",
        "Approach": "Frozen Multilingual MPNet + Logistic Head",
        "Modality": "Text Reports",
        "Validation Protocol": "5-Fold OOF (58 studies)",
        "Macro ROC-AUC": round(macro_auc, 4)
    }
]

benchmark_df = pd.DataFrame(benchmark_data)

print("\n" + "=" * 105)
print("BENCHMARK COMPARISON TABLE")
print("=" * 105)
print(benchmark_df.to_string(index=False))
print("=" * 105)

benchmark_df.to_csv("benchmark_comparison.csv", index=False)
print("✅ Benchmark comparison saved to 'benchmark_comparison.csv'")
