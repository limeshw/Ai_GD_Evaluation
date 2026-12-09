import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error,
    confusion_matrix,
    classification_report
)
import joblib

# -------------------------------------------------------------
# 1. Reproducibility & Device Configuration
# -------------------------------------------------------------
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[Device] Using compute device: {device}")

# Directories setup
os.makedirs('Audio Module/output/plots', exist_ok=True)
os.makedirs('Audio Module/models', exist_ok=True)

# -------------------------------------------------------------
# 2. Data Ingestion & Feature Selection
# -------------------------------------------------------------
csv_path = 'Audio Module/output/audio_training_dataset.csv'
df = pd.read_csv(csv_path)
print(f"[Data] Loaded dataset from '{csv_path}' with shape: {df.shape}")

# Categorized Feature Dropouts
meta_cols = [
    'gd_id', 'topic', 'original_filename', 'archived_audio_path', 'speaker_id',
    'participant_id', 'participant_name', 'extraction_timestamp', 'processing_version', 'quality_warnings'
]
target_cols = [
    'Participation_Score', 'Fluency_Score', 'Vocal_Delivery_Score', 'Etiquette_Score'
]
# Biological confounders (prevents gender pitch bias while retaining modulation std/iqr)
confounder_cols = ['pitch_mean_hz', 'pitch_min_hz', 'pitch_max_hz']
# Redundant / collinear metrics
collinear_cols = ['speaking_dominance', 'pitch_range_hz', 'mean_turn_transition_gap_sec']

drop_cols = set(meta_cols + target_cols + confounder_cols + collinear_cols)
feature_cols = [c for c in df.columns if c not in drop_cols]
print(f"[Features] Filtered down to {len(feature_cols)} clean audio features (dropped {len(drop_cols)} cols).")

X = df[feature_cols].copy()
Y = df[target_cols].copy()
groups = df['gd_id'].values

# -------------------------------------------------------------
# 3. GroupShuffleSplit (Prevent Acoustic & Room Leakage)
# -------------------------------------------------------------
gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
train_idx, test_idx = next(gss.split(X, Y, groups=groups))

train_gds = set(groups[train_idx])
test_gds = set(groups[test_idx])
print(f"[Split] Train Set: {len(train_idx)} samples across {len(train_gds)} GDs")
print(f"[Split] Test Set : {len(test_idx)} samples across {len(test_gds)} GDs (completely unseen)")

# Preprocessing: Imputation & Standardization
imputer = SimpleImputer(strategy='median')
scaler = StandardScaler()

X_train_imp = imputer.fit_transform(X.iloc[train_idx])
X_train_scaled = scaler.fit_transform(X_train_imp)

X_test_imp = imputer.transform(X.iloc[test_idx])
X_test_scaled = scaler.transform(X_test_imp)

Y_train = Y.iloc[train_idx].values
Y_test = Y.iloc[test_idx].values

# Convert to PyTorch Tensors
X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32).to(device)
Y_train_tensor = torch.tensor(Y_train, dtype=torch.float32).to(device)
X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32).to(device)
Y_test_tensor = torch.tensor(Y_test, dtype=torch.float32).to(device)

# -------------------------------------------------------------
# 4. Multi-Task Deep Neural Network Architecture
# -------------------------------------------------------------
class AudioMultiTaskNet(nn.Module):
    def __init__(self, in_features, num_targets=4, dropout_rate=0.20):
        super().__init__()
        # Shared Acoustic Representation Trunk with neat dropout
        self.shared_trunk = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(dropout_rate * 0.75)
        )
        # Dedicated heads for each dimension
        self.head_participation = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
        self.head_fluency = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
        self.head_vocal = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))
        self.head_etiquette = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        feat = self.shared_trunk(x)
        p = self.head_participation(feat)
        f = self.head_fluency(feat)
        v = self.head_vocal(feat)
        e = self.head_etiquette(feat)
        return torch.cat([p, f, v, e], dim=1)

model = AudioMultiTaskNet(in_features=len(feature_cols), num_targets=4, dropout_rate=0.20).to(device)

# Loss & Optimization (SmoothL1 / Huber Loss for robustness to outliers)
criterion = nn.SmoothL1Loss()
optimizer = torch.optim.AdamW(model.parameters(), lr=0.008, weight_decay=1e-3)
EPOCHS = 200
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-4)

# -------------------------------------------------------------
# 5. Training Loop across Epochs with Loss & Accuracy Tracking
# -------------------------------------------------------------
history = {
    'epoch': [],
    'train_loss': [],
    'test_loss': [],
    'train_acc': [],
    'test_acc': []
}

TOLERANCE = 0.75  # Standard score tolerance margin (+- 0.75 grade points)

print(f"\n[Training] Starting Multi-Task Deep Model training for {EPOCHS} epochs...")
for epoch in range(1, EPOCHS + 1):
    model.train()
    optimizer.zero_grad()
    train_preds = model(X_train_tensor)
    loss = criterion(train_preds, Y_train_tensor)
    loss.backward()
    optimizer.step()
    scheduler.step()

    # Evaluation step per epoch
    model.eval()
    with torch.no_grad():
        test_preds = model(X_test_tensor)
        test_loss = criterion(test_preds, Y_test_tensor)

        # Accuracy: percentage of predictions within +- 0.75 marks of ground truth
        train_acc = (torch.abs(train_preds - Y_train_tensor) <= TOLERANCE).float().mean().item() * 100.0
        test_acc = (torch.abs(test_preds - Y_test_tensor) <= TOLERANCE).float().mean().item() * 100.0

    history['epoch'].append(epoch)
    history['train_loss'].append(loss.item())
    history['test_loss'].append(test_loss.item())
    history['train_acc'].append(train_acc)
    history['test_acc'].append(test_acc)

    if epoch % 25 == 0 or epoch == EPOCHS:
        print(f"Epoch {epoch:3d}/{EPOCHS} | Train Loss: {loss.item():.4f} | Test Loss: {test_loss.item():.4f} | "
              f"Train Acc: {train_acc:5.1f}% | Test Acc: {test_acc:5.1f}%")

# -------------------------------------------------------------
# 6. Final Test Set Evaluation & Continuous Metrics
# -------------------------------------------------------------
model.eval()
with torch.no_grad():
    y_test_pred = model(X_test_tensor).cpu().numpy()

print("\n" + "="*70)
print(f"{'Target Dimension':<24} | {'Test R2':>8} | {'Test MAE':>8} | {'Test RMSE':>9}")
print("="*70)

metrics_report = {}
for i, col in enumerate(target_cols):
    r2 = r2_score(Y_test[:, i], y_test_pred[:, i])
    mae = mean_absolute_error(Y_test[:, i], y_test_pred[:, i])
    rmse = np.sqrt(mean_squared_error(Y_test[:, i], y_test_pred[:, i]))
    metrics_report[col] = {'r2': round(r2, 4), 'mae': round(mae, 4), 'rmse': round(rmse, 4)}
    print(f"{col:<24} | {r2:>+8.4f} | {mae:>8.4f} | {rmse:>9.4f}")
print("="*70)

# -------------------------------------------------------------
# 7. Qualitative Rubric Discretization (Tiers for Classification)
# -------------------------------------------------------------
TIER_LABELS = ['Developing (<8.2)', 'Proficient (8.2-9.3)', 'Exemplary (>=9.3)']

def discretize_scores(vals):
    tiers = []
    for v in vals:
        if v < 8.2:
            tiers.append('Developing (<8.2)')
        elif v < 9.3:
            tiers.append('Proficient (8.2-9.3)')
        else:
            tiers.append('Exemplary (>=9.3)')
    return np.array(tiers)

# -------------------------------------------------------------
# 8. Visualizations: Loss & Accuracy Curves
# -------------------------------------------------------------
plt.figure(figsize=(14, 5))

# Subplot 1: Loss Curve
plt.subplot(1, 2, 1)
plt.plot(history['epoch'], history['train_loss'], label='Training Loss', color='#2563eb', linewidth=2)
plt.plot(history['epoch'], history['test_loss'], label='Testing Loss', color='#dc2626', linewidth=2, linestyle='--')
plt.title('Training & Testing Loss Curve (Smooth L1)', fontsize=13, fontweight='bold', pad=10)
plt.xlabel('Epoch', fontsize=11)
plt.ylabel('Loss', fontsize=11)
plt.grid(True, linestyle=':', alpha=0.6)
plt.legend(frameon=True, fontsize=10)

# Subplot 2: Accuracy Curve
plt.subplot(1, 2, 2)
plt.plot(history['epoch'], history['train_acc'], label='Training Accuracy', color='#059669', linewidth=2)
plt.plot(history['epoch'], history['test_acc'], label='Testing Accuracy', color='#d97706', linewidth=2, linestyle='--')
plt.title(f'Evaluation Accuracy (Within ±{TOLERANCE} Score Tolerance)', fontsize=13, fontweight='bold', pad=10)
plt.xlabel('Epoch', fontsize=11)
plt.ylabel('Accuracy (%)', fontsize=11)
plt.grid(True, linestyle=':', alpha=0.6)
plt.legend(frameon=True, fontsize=10)

plt.tight_layout()
curve_path = 'Audio Module/output/plots/loss_and_accuracy_curves.png'
plt.savefig(curve_path, dpi=300)
plt.close()
print(f"[Plot] Saved Loss & Accuracy curves to: '{curve_path}'")

# -------------------------------------------------------------
# 9. Visualizations: Confusion Matrices (4 Dimensions)
# -------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(13, 11))
axes = axes.flatten()

all_classification_reports = {}

for idx, col in enumerate(target_cols):
    y_true_tiers = discretize_scores(Y_test[:, idx])
    y_pred_tiers = discretize_scores(y_test_pred[:, idx])

    cm = confusion_matrix(y_true_tiers, y_pred_tiers, labels=TIER_LABELS)
    ax = axes[idx]
    
    # Draw heatmap using imshow
    im = ax.imshow(cm, cmap='Blues', interpolation='nearest')
    ax.set_title(f'Confusion Matrix: {col.replace("_", " ")}', fontsize=12, fontweight='bold', pad=8)
    
    # Tick marks
    tick_marks = np.arange(len(TIER_LABELS))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels(TIER_LABELS, rotation=25, ha='right', fontsize=9)
    ax.set_yticklabels(TIER_LABELS, fontsize=9)
    ax.set_xlabel('Predicted Label', fontsize=10)
    ax.set_ylabel('True Label', fontsize=10)

    # Annotate numbers inside matrix
    thresh = cm.max() / 2.0 if cm.max() > 0 else 1.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val = cm[i, j]
            ax.text(j, i, format(val, 'd'),
                    ha="center", va="center",
                    color="white" if val > thresh else "black",
                    fontweight='bold', fontsize=11)

    # Store classification report dict
    report = classification_report(y_true_tiers, y_pred_tiers, labels=TIER_LABELS, output_dict=True, zero_division=0)
    all_classification_reports[col] = report

plt.tight_layout()
cm_path = 'Audio Module/output/plots/confusion_matrices.png'
plt.savefig(cm_path, dpi=300)
plt.close()
print(f"[Plot] Saved Confusion Matrices to: '{cm_path}'")

# -------------------------------------------------------------
# 10. Visualizations: Classification Report Heatmap
# -------------------------------------------------------------
# Create summary matrix: Rows = Targets x Tiers, Cols = [Precision, Recall, F1-Score]
report_rows = []
row_labels = []
for col in target_cols:
    rep = all_classification_reports[col]
    short_name = col.replace('_Score', '')
    for tier in TIER_LABELS:
        tier_data = rep.get(tier, {'precision': 0.0, 'recall': 0.0, 'f1-score': 0.0})
        report_rows.append([tier_data['precision'], tier_data['recall'], tier_data['f1-score']])
        row_labels.append(f"{short_name} - {tier.split(' ')[0]}")

report_matrix = np.array(report_rows)
metrics_cols = ['Precision', 'Recall', 'F1-Score']

plt.figure(figsize=(9, 10))
plt.imshow(report_matrix, cmap='YlGnBu', aspect='auto', vmin=0.0, vmax=1.0)
plt.colorbar(label='Metric Value')
plt.title('Classification Report Heatmap (By Dimension & Rubric Tier)', fontsize=13, fontweight='bold', pad=12)

plt.xticks(np.arange(len(metrics_cols)), metrics_cols, fontsize=11, fontweight='bold')
plt.yticks(np.arange(len(row_labels)), row_labels, fontsize=10)

for i in range(report_matrix.shape[0]):
    for j in range(report_matrix.shape[1]):
        val = report_matrix[i, j]
        plt.text(j, i, f"{val:.2f}", ha='center', va='center',
                 color="white" if val > 0.65 else "black", fontweight='bold', fontsize=10)

plt.tight_layout()
rep_path = 'Audio Module/output/plots/classification_report_heatmap.png'
plt.savefig(rep_path, dpi=300)
plt.close()
print(f"[Plot] Saved Classification Report Heatmap to: '{rep_path}'")

# -------------------------------------------------------------
# 11. Model Persistence
# -------------------------------------------------------------
# 1. PyTorch model bundle
torch_bundle = {
    'model_state_dict': model.state_dict(),
    'feature_cols': feature_cols,
    'target_cols': target_cols,
    'tolerance': TOLERANCE,
    'epochs': EPOCHS
}
torch_model_path = 'Audio Module/models/audio_evaluator_torch.pt'
torch.save(torch_bundle, torch_model_path)
print(f"[Save] PyTorch model saved to: '{torch_model_path}'")

# 2. Imputer & Scaler
scaler_bundle = {
    'imputer': imputer,
    'scaler': scaler,
    'feature_cols': feature_cols
}
scaler_path = 'Audio Module/models/audio_preprocessor.joblib'
joblib.dump(scaler_bundle, scaler_path)
print(f"[Save] Preprocessing pipeline saved to: '{scaler_path}'")

# 3. Training Evaluation Summary JSON
report_json_path = 'Audio Module/output/training_evaluation_report.json'
with open(report_json_path, 'w', encoding='utf-8') as f:
    json.dump({
        'metrics_report': metrics_report,
        'classification_reports': all_classification_reports,
        'final_train_loss': history['train_loss'][-1],
        'final_test_loss': history['test_loss'][-1],
        'final_train_acc': history['train_acc'][-1],
        'final_test_acc': history['test_acc'][-1],
        'tolerance': TOLERANCE,
        'num_features': len(feature_cols),
        'train_samples': len(train_idx),
        'test_samples': len(test_idx)
    }, f, indent=2)
print(f"[Save] Audit metrics report saved to: '{report_json_path}'")

print("\n" + "#"*70)
print("TRAINING PIPELINE EXECUTION COMPLETED SUCCESSFULLY!")
print("#"*70)
