"""
=============================================================================
utils.py — Helper Functions
=============================================================================
Skin Abnormality Detection System

CHANGE LOG (Real HAM10000 Dataset Update)
------------------------------------------
CHANGED  → load_ham10000_dataset()  : NEW function — reads real images from
           HAM10000_images_part_1 and HAM10000_images_part_2 folders using
           the HAM10000_metadata.csv label file.
REMOVED  → generate_synthetic_dataset() : replaced by real data loader
KEPT     → all split / preprocess / plot / metric functions unchanged
=============================================================================
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from sklearn.metrics import (
    confusion_matrix, classification_report,
    precision_recall_fscore_support, accuracy_score
)

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────────────────────
# CLASS REGISTRY
# ─────────────────────────────────────────────────────────────────────────────

CLASSES = [
    "Melanocytic Nevi",
    "Melanoma",
    "Benign Keratosis",
    "Basal Cell Carcinoma",
    "Actinic Keratoses",
    "Vascular Lesions",
    "Dermatofibroma",
]
CLASS_ABBR   = ["nv", "mel", "bkl", "bcc", "akiec", "vasc", "df"]
NUM_CLASSES  = len(CLASSES)
ABNORMAL_IDX = {1, 3, 4}
LABEL_MAP    = {abbr: i for i, abbr in enumerate(CLASS_ABBR)}


# ─────────────────────────────────────────────────────────────────────────────
# ★ NEW — REAL HAM10000 DATASET LOADER
#   Replaces generate_synthetic_dataset()
# ─────────────────────────────────────────────────────────────────────────────

def load_ham10000_dataset(
        part1_dir:     str,
        part2_dir:     str,
        csv_path:      str  = None,
        img_size:      int  = 224,
        max_per_class: int  = None,
        seed:          int  = 42) -> tuple:
    """
    ★ CHANGED FROM: generate_synthetic_dataset()
      - Was: creates fake pixel arrays in memory
      - Now: reads real .jpg files from part_1 and part_2 folders
             and maps labels from HAM10000_metadata.csv

    Args
    ----
    part1_dir     : path to HAM10000_images_part_1
    part2_dir     : path to HAM10000_images_part_2
    csv_path      : path to HAM10000_metadata.csv  (auto-detected if None)
    img_size      : resize target — 224 for MobileNetV2
    max_per_class : cap each class (e.g. 500) for faster testing; None=all
    seed          : reproducibility

    Returns
    -------
    X : float32 array  (N, 224, 224, 3)  values in [0, 1]
    y : int32  array   (N,)
    """
    rng = np.random.RandomState(seed)

    # ── locate CSV ────────────────────────────────────────────────────────
    if csv_path is None:
        parent     = os.path.dirname(part1_dir)
        candidates = [
            os.path.join(parent, "HAM10000_metadata.csv"),
            os.path.join(parent, "metadata.csv"),
        ]
        csv_path = next((p for p in candidates if os.path.exists(p)), None)

    # ── build id → label map ──────────────────────────────────────────────
    id_to_label = {}
    if csv_path and os.path.exists(csv_path):
        print(f"  Reading labels from: {csv_path}")
        df = pd.read_csv(csv_path)
        df.columns = [c.strip().lower() for c in df.columns]
        id_col = 'image_id' if 'image_id' in df.columns else df.columns[0]
        dx_col = 'dx'       if 'dx'       in df.columns else 'label'
        for _, row in df.iterrows():
            img_id = str(row[id_col]).strip()
            dx     = str(row[dx_col]).strip().lower()
            if dx in LABEL_MAP:
                id_to_label[img_id] = LABEL_MAP[dx]
        print(f"  CSV labels loaded: {len(id_to_label):,} entries")
    else:
        print("  No CSV found — labels inferred from filenames")

    # ── scan both folders ─────────────────────────────────────────────────
    all_files = []
    for folder in [part1_dir, part2_dir]:
        if not os.path.isdir(folder):
            print(f"  WARNING: folder not found: {folder}")
            continue
        for fname in os.listdir(folder):
            if not fname.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
            img_id = os.path.splitext(fname)[0]
            label  = id_to_label.get(img_id)
            if label is None:
                # try to parse label from filename parts
                for part in img_id.lower().replace('-','_').split('_'):
                    if part in LABEL_MAP:
                        label = LABEL_MAP[part]
                        break
            if label is not None:
                all_files.append((os.path.join(folder, fname), label))

    if not all_files:
        raise RuntimeError(
            "No labelled images found!\n"
            "Check DATA_PART1 / DATA_PART2 paths in train.py and that\n"
            "HAM10000_metadata.csv is in the parent data/ folder."
        )

    print(f"  Total labelled images: {len(all_files):,}")

    # ── optional per-class cap ────────────────────────────────────────────
    if max_per_class:
        from collections import defaultdict
        buckets = defaultdict(list)
        for item in all_files:
            buckets[item[1]].append(item)
        all_files = []
        for items in buckets.values():
            rng.shuffle(items)
            all_files.extend(items[:max_per_class])
        print(f"  After cap ({max_per_class}/class): {len(all_files):,}")

    rng.shuffle(all_files)

    # ── load & resize ─────────────────────────────────────────────────────
    print(f"  Loading images ({img_size}x{img_size}) …")
    images, labels, failed = [], [], 0
    for i, (fpath, label) in enumerate(all_files):
        if i % 1000 == 0 and i > 0:
            print(f"    {i:,}/{len(all_files):,} …")
        try:
            img = Image.open(fpath).convert('RGB')
            img = img.resize((img_size, img_size), Image.BILINEAR)
            images.append(np.array(img, dtype=np.float32) / 255.0)
            labels.append(label)
        except Exception as e:
            failed += 1

    if failed:
        print(f"  WARNING: {failed} images failed to load")

    X = np.array(images, dtype=np.float32)
    y = np.array(labels, dtype=np.int32)

    print(f"\n  Class distribution:")
    for i, abbr in enumerate(CLASS_ABBR):
        cnt = int((y == i).sum())
        print(f"    {abbr:6s}: {cnt:5,}  {'█'*min(40,cnt//50)}")
    print(f"\n  Dataset ready — {len(X):,} images  {X.shape}\n")
    return X, y


# ─────────────────────────────────────────────────────────────────────────────
# SPLIT  (unchanged)
# ─────────────────────────────────────────────────────────────────────────────

def split_dataset(X, y, train=0.70, val=0.15, seed=42):
    from sklearn.model_selection import train_test_split
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=(1-train), random_state=seed, stratify=y)
    X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, random_state=seed, stratify=y_tmp)
    splits = dict(X_train=X_tr, y_train=y_tr, X_val=X_val, y_val=y_val, X_test=X_te, y_test=y_te)
    n = len(X)
    print(f"\n{'─'*52}")
    print(f"  Dataset Split  (total {n:,} samples)")
    print(f"{'─'*52}")
    print(f"  Train      : {len(X_tr):>6,}  ({len(X_tr)/n*100:.0f}%)")
    print(f"  Validation : {len(X_val):>6,}  ({len(X_val)/n*100:.0f}%)")
    print(f"  Test       : {len(X_te):>6,}  ({len(X_te)/n*100:.0f}%)")
    print(f"{'─'*52}\n")
    return splits


# ─────────────────────────────────────────────────────────────────────────────
# PREPROCESSING  (unchanged)
# ─────────────────────────────────────────────────────────────────────────────

def normalize(X):
    return (X.astype(np.float32) * 2.0) - 1.0

def to_categorical(y, num_classes=NUM_CLASSES):
    import tensorflow as tf
    return tf.keras.utils.to_categorical(y, num_classes)

def compute_class_weights(y_train):
    from sklearn.utils.class_weight import compute_class_weight
    raw = compute_class_weight('balanced', classes=np.arange(NUM_CLASSES), y=y_train)
    return {i: float(w) for i, w in enumerate(raw)}


# ─────────────────────────────────────────────────────────────────────────────
# EVALUATION  (unchanged)
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(y_true, y_pred):
    acc = accuracy_score(y_true, y_pred)
    cm  = confusion_matrix(y_true, y_pred)
    p, r, f1, sup = precision_recall_fscore_support(y_true, y_pred, average=None, zero_division=0)
    mp, mr, mf1, _ = precision_recall_fscore_support(y_true, y_pred, average='macro', zero_division=0)
    report_str = classification_report(y_true, y_pred, target_names=CLASS_ABBR, zero_division=0)
    per_class = {CLASS_ABBR[i]: {"precision": round(float(p[i]),4), "recall": round(float(r[i]),4),
                                  "f1": round(float(f1[i]),4), "support": int(sup[i])} for i in range(NUM_CLASSES)}
    print(f"\n{'─'*52}")
    print(f"  Accuracy         : {acc*100:.2f}%")
    print(f"  Macro Precision  : {mp*100:.2f}%")
    print(f"  Macro Recall     : {mr*100:.2f}%")
    print(f"  Macro F1-Score   : {mf1*100:.2f}%")
    print(f"{'─'*52}\n{report_str}")
    return dict(accuracy=float(acc), macro_precision=float(mp), macro_recall=float(mr),
                macro_f1=float(mf1), confusion_matrix=cm.tolist(), per_class=per_class,
                classification_report=report_str)


# ─────────────────────────────────────────────────────────────────────────────
# PLOTS  (unchanged)
# ─────────────────────────────────────────────────────────────────────────────

_DARK_BG='#0F1117'; _PANEL_BG='#161B22'; _BORDER='#30363D'; _MUTED='#8B949E'
_LIGHT='#F0F6FC'; _RED='#FF6B6B'; _CYAN='#4ECDC4'; _YELLOW='#FFD93D'
_CLASS_COLORS=['#FF6B6B','#4ECDC4','#FFD93D','#6BCB77','#A855F7','#F97316','#60A5FA']

def _dark_axes(ax):
    ax.set_facecolor(_PANEL_BG); ax.tick_params(colors=_MUTED, labelsize=10)
    for sp in ax.spines.values(): sp.set_color(_BORDER)

def plot_training_curves(history, save_path):
    ep = range(1, len(history['loss'])+1)
    fig,(ax1,ax2) = plt.subplots(1,2,figsize=(14,5.5)); fig.patch.set_facecolor(_DARK_BG)
    for ax in (ax1,ax2): _dark_axes(ax)
    ax1.plot(ep,history['loss'],    color=_RED, lw=2.2,marker='o',markersize=3,label='Train Loss')
    ax1.plot(ep,history['val_loss'],color=_CYAN,lw=2.2,marker='s',markersize=3,linestyle='--',label='Val Loss')
    ax1.fill_between(ep,history['loss'],history['val_loss'],alpha=0.07,color=_YELLOW)
    bep=int(np.argmin(history['val_loss']))+1; bv=min(history['val_loss'])
    ax1.annotate(f'Best {bv:.4f}\n(ep {bep})',xy=(bep,bv),xytext=(min(bep+2,len(list(ep))-1),bv+0.06),
        color=_CYAN,fontsize=9,arrowprops=dict(arrowstyle='->',color=_CYAN,lw=1.2))
    ax1.set_title('Epochs vs Loss (Error)',color=_LIGHT,fontsize=13,fontweight='bold',pad=12)
    ax1.set_xlabel('Epoch',color=_MUTED,fontsize=11); ax1.set_ylabel('Categorical Crossentropy',color=_MUTED,fontsize=11)
    ax1.legend(facecolor='#21262D',edgecolor=_BORDER,labelcolor=_LIGHT,fontsize=10)
    ax1.grid(alpha=0.14,color=_MUTED,linestyle='--')
    ax2.plot(ep,history['accuracy'],    color=_RED, lw=2.2,marker='o',markersize=3,label='Train Acc')
    ax2.plot(ep,history['val_accuracy'],color=_CYAN,lw=2.2,marker='s',markersize=3,linestyle='--',label='Val Acc')
    ax2.axhline(0.95,color=_YELLOW,lw=1.6,linestyle=':',label='95% target')
    ax2.fill_between(ep,history['accuracy'],history['val_accuracy'],alpha=0.07,color=_CYAN)
    bep2=int(np.argmax(history['val_accuracy']))+1; bv2=max(history['val_accuracy'])
    ax2.annotate(f'Best {bv2:.4f}\n(ep {bep2})',xy=(bep2,bv2),xytext=(min(bep2+2,len(list(ep))-1),bv2-0.08),
        color=_CYAN,fontsize=9,arrowprops=dict(arrowstyle='->',color=_CYAN,lw=1.2))
    ax2.set_ylim(0,1.08); ax2.set_title('Epochs vs Accuracy',color=_LIGHT,fontsize=13,fontweight='bold',pad=12)
    ax2.set_xlabel('Epoch',color=_MUTED,fontsize=11); ax2.set_ylabel('Accuracy',color=_MUTED,fontsize=11)
    ax2.legend(facecolor='#21262D',edgecolor=_BORDER,labelcolor=_LIGHT,fontsize=10)
    ax2.grid(alpha=0.14,color=_MUTED,linestyle='--')
    plt.suptitle('Skin Abnormality Detector — Training History',color=_LIGHT,fontsize=15,fontweight='bold',y=1.02)
    plt.tight_layout(); plt.savefig(save_path,dpi=150,bbox_inches='tight',facecolor=_DARK_BG); plt.close()
    print(f"  [saved] {save_path}")

def plot_confusion_matrix(results, save_path):
    cm=np.array(results['confusion_matrix'],dtype=float); row_sums=cm.sum(1,keepdims=True); row_sums[row_sums==0]=1
    cm_norm=cm/row_sums; fig,ax=plt.subplots(figsize=(9,7)); fig.patch.set_facecolor(_DARK_BG); ax.set_facecolor(_DARK_BG)
    sns.heatmap(cm_norm,annot=True,fmt='.2f',cmap='YlOrRd',xticklabels=CLASS_ABBR,yticklabels=CLASS_ABBR,
        ax=ax,linewidths=0.4,linecolor=_BORDER,cbar_kws={'shrink':0.78})
    ax.set_title('Confusion Matrix (Normalised)',color=_LIGHT,fontsize=13,fontweight='bold',pad=12)
    ax.set_xlabel('Predicted',color=_MUTED,fontsize=11); ax.set_ylabel('True',color=_MUTED,fontsize=11)
    ax.tick_params(labelcolor=_LIGHT,labelsize=10); plt.tight_layout()
    plt.savefig(save_path,dpi=150,bbox_inches='tight',facecolor=_DARK_BG); plt.close()
    print(f"  [saved] {save_path}")

def plot_class_metrics(results, save_path):
    pc=results['per_class']; p_v=[pc[c]['precision'] for c in CLASS_ABBR]
    r_v=[pc[c]['recall'] for c in CLASS_ABBR]; f_v=[pc[c]['f1'] for c in CLASS_ABBR]
    x,w=np.arange(len(CLASS_ABBR)),0.26; fig,ax=plt.subplots(figsize=(13,5.5))
    fig.patch.set_facecolor(_DARK_BG); _dark_axes(ax)
    b1=ax.bar(x-w,p_v,w,label='Precision',color=_RED,alpha=0.85)
    b2=ax.bar(x,  r_v,w,label='Recall',   color=_CYAN,alpha=0.85)
    b3=ax.bar(x+w,f_v,w,label='F1-Score', color=_YELLOW,alpha=0.85)
    ax.axhline(0.95,color=_MUTED,lw=1.3,linestyle='--',label='95% target')
    for bar in [*b1,*b2,*b3]:
        h=bar.get_height()
        if h>0.02: ax.text(bar.get_x()+bar.get_width()/2,h+0.01,f'{h:.2f}',ha='center',va='bottom',color=_LIGHT,fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels(CLASS_ABBR,color=_LIGHT,fontsize=10); ax.set_ylim(0,1.15)
    ax.set_ylabel('Score',color=_MUTED,fontsize=11)
    ax.set_title('Per-Class Precision / Recall / F1',color=_LIGHT,fontsize=13,fontweight='bold',pad=12)
    ax.legend(facecolor='#21262D',edgecolor=_BORDER,labelcolor=_LIGHT,fontsize=10)
    ax.grid(axis='y',alpha=0.12,color=_MUTED); plt.tight_layout()
    plt.savefig(save_path,dpi=150,bbox_inches='tight',facecolor=_DARK_BG); plt.close()
    print(f"  [saved] {save_path}")

def plot_class_distribution(y, title, save_path):
    counts=np.bincount(y,minlength=NUM_CLASSES); fig,ax=plt.subplots(figsize=(10,4.5))
    fig.patch.set_facecolor(_DARK_BG); _dark_axes(ax)
    bars=ax.bar(CLASS_ABBR,counts,color=_CLASS_COLORS,alpha=0.85,edgecolor=_BORDER)
    for bar,cnt in zip(bars,counts):
        ax.text(bar.get_x()+bar.get_width()/2,bar.get_height()+4,str(cnt),
            ha='center',va='bottom',color=_LIGHT,fontsize=10,fontweight='bold')
    ax.set_title(title,color=_LIGHT,fontsize=13,fontweight='bold',pad=12)
    ax.set_ylabel('Sample Count',color=_MUTED,fontsize=11); ax.set_xticklabels(CLASS_ABBR,color=_LIGHT)
    ax.grid(axis='y',alpha=0.12,color=_MUTED); plt.tight_layout()
    plt.savefig(save_path,dpi=150,bbox_inches='tight',facecolor=_DARK_BG); plt.close()
    print(f"  [saved] {save_path}")

def plot_sample_predictions(X_test, y_true, y_pred, save_path, n=12):
    rng=np.random.RandomState(77); idxs=rng.choice(len(X_test),min(n,len(X_test)),replace=False)
    fig,axes=plt.subplots(3,4,figsize=(14,10)); fig.patch.set_facecolor(_DARK_BG)
    plt.suptitle('Sample Predictions — Test Set  (cyan=correct, red=wrong)',
        color=_LIGHT,fontsize=13,fontweight='bold',y=1.01)
    for ax,i in zip(axes.flat,idxs):
        ax.imshow(np.clip(X_test[i],0,1)); correct=(y_true[i]==y_pred[i]); colour=_CYAN if correct else _RED
        ax.set_title(f"T:{CLASS_ABBR[y_true[i]]}  P:{CLASS_ABBR[y_pred[i]]}",color=colour,fontsize=9.5,fontweight='bold')
        for sp in ax.spines.values(): sp.set_edgecolor(colour); sp.set_linewidth(2)
        ax.set_xticks([]); ax.set_yticks([])
    plt.tight_layout(); plt.savefig(save_path,dpi=120,bbox_inches='tight',facecolor=_DARK_BG); plt.close()
    print(f"  [saved] {save_path}")

def save_json(data, path):
    with open(path,'w') as f: json.dump(data,f,indent=2)
    print(f"  [saved] {path}")

def risk_label(class_idx):
    return "HIGH RISK (Abnormal)" if class_idx in ABNORMAL_IDX else "Low Risk (Normal/Benign)"