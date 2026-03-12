"""
DREAMT Dataset loader for PPG sleep staging.

Handles:
    - Loading CSV files from DREAMT dataset (PPG + GSR/EDA)
    - Sleep stage mapping (3-class and 4-class)
    - Segmenting continuous PPG/GSR into fixed-length sequences
    - Leave-One-Subject-Out (LOSO) cross-validation splits
"""

import os
import csv
import numpy as np
import torch
from torch.utils.data import Dataset


# ============================================================
# Sleep Stage Mappings
# ============================================================

# 3-class: Wake / NREM / REM
STAGE_MAP_3CLASS = {
    'W': 0,    # Wake
    'N1': 1,   # NREM (Light + Deep combined)
    'N2': 1,
    'N3': 1,
    'R': 2,    # REM
}

# 4-class: Wake / Light(N1+N2) / Deep(N3) / REM
STAGE_MAP_4CLASS = {
    'W': 0,    # Wake
    'N1': 1,   # Light sleep
    'N2': 1,
    'N3': 2,   # Deep sleep
    'R': 3,    # REM
}

CLASS_NAMES_3 = ['Wake', 'NREM', 'REM']
CLASS_NAMES_4 = ['Wake', 'Light', 'Deep', 'REM']

# DREAMT sampling rate
DREAMT_FS = 64  # Hz (BVP from Empatica E4)

# SleepPPGNet expected sampling rate
MODEL_FS = 1024.0 / 30.0  # ~34.13 Hz (original paper)

# Each 30-second epoch = 64 * 30 = 1920 samples at 64Hz
EPOCH_SAMPLES_64HZ = DREAMT_FS * 30  # 1920

# Target: 10 hours = 1200 epochs
TARGET_EPOCHS = 1200
TARGET_SAMPLES = TARGET_EPOCHS * EPOCH_SAMPLES_64HZ  # 1200 * 1920 = 2,304,000


def load_dreamt_subject(csv_path, load_gsr=False):
    """Load a single DREAMT subject CSV file.

    Args:
        csv_path: Path to the CSV file (e.g., S002_whole_df.csv)
        load_gsr: Whether to also load the EDA (GSR) column

    Returns:
        bvp: numpy array of BVP (PPG) signal, shape (N,)
        stages: list of sleep stage labels (one per sample at 64Hz)
        eda: numpy array of EDA (GSR) signal, shape (N,) — only if load_gsr=True
    """
    bvp_values = []
    stage_values = []
    eda_values = []

    with open(csv_path, 'r') as f:
        reader = csv.reader(f)
        header = next(reader)
        bvp_idx = header.index('BVP')
        stage_idx = header.index('Sleep_Stage')
        eda_idx = header.index('EDA') if load_gsr and 'EDA' in header else None

        for row in reader:
            bvp_values.append(float(row[bvp_idx]))
            stage_values.append(row[stage_idx])
            if eda_idx is not None:
                eda_values.append(float(row[eda_idx]))

    bvp = np.array(bvp_values, dtype=np.float32)
    stages = stage_values

    if load_gsr and eda_idx is not None:
        eda = np.array(eda_values, dtype=np.float32)
        return bvp, stages, eda
    return bvp, stages, None


def process_subject(bvp, stages, n_classes=4, target_epochs=TARGET_EPOCHS, eda=None):
    """Process a single subject's data into epoch-aligned segments.

    Args:
        bvp: numpy array of raw BVP signal
        stages: list of stage labels (one per sample)
        n_classes: 3 or 4
        target_epochs: number of epochs per sequence
        eda: numpy array of EDA (GSR) signal (optional, same length as bvp)

    Returns:
        List of (ppg_segment, labels[, gsr_segment]) tuples
    """
    stage_map = STAGE_MAP_3CLASS if n_classes == 3 else STAGE_MAP_4CLASS

    # Step 1: Find first non-Preparation sample
    start_idx = 0
    for i, s in enumerate(stages):
        if s != 'P' and s != 'Missing' and s != '':
            start_idx = i
            break

    start_idx = (start_idx // EPOCH_SAMPLES_64HZ) * EPOCH_SAMPLES_64HZ

    bvp = bvp[start_idx:]
    stages = stages[start_idx:]
    if eda is not None:
        eda = eda[start_idx:]

    # Step 2: Compute epoch-level labels
    n_samples = len(bvp)
    n_epochs = n_samples // EPOCH_SAMPLES_64HZ
    epoch_labels = []

    for i in range(n_epochs):
        s_start = i * EPOCH_SAMPLES_64HZ
        s_end = (i + 1) * EPOCH_SAMPLES_64HZ
        epoch_stages = stages[s_start:s_end]

        stage_counts = {}
        for s in epoch_stages:
            if s in stage_map:
                label = stage_map[s]
                stage_counts[label] = stage_counts.get(label, 0) + 1

        if stage_counts:
            epoch_labels.append(max(stage_counts, key=stage_counts.get))
        else:
            epoch_labels.append(-1)

    epoch_labels = np.array(epoch_labels, dtype=np.int64)

    # Step 3: Segment
    bvp = bvp[:n_epochs * EPOCH_SAMPLES_64HZ]
    if eda is not None:
        eda = eda[:n_epochs * EPOCH_SAMPLES_64HZ]

    segments = []
    if n_epochs >= target_epochs:
        for start_epoch in range(0, n_epochs - target_epochs + 1, target_epochs):
            s_start = start_epoch * EPOCH_SAMPLES_64HZ
            s_end = (start_epoch + target_epochs) * EPOCH_SAMPLES_64HZ
            ppg_seg = bvp[s_start:s_end]
            label_seg = epoch_labels[start_epoch:start_epoch + target_epochs]

            valid_ratio = np.mean(label_seg >= 0)
            if valid_ratio < 0.8:
                continue

            if np.any(label_seg < 0):
                for j in range(len(label_seg)):
                    if label_seg[j] < 0:
                        for offset in range(1, len(label_seg)):
                            if j - offset >= 0 and label_seg[j - offset] >= 0:
                                label_seg[j] = label_seg[j - offset]
                                break
                            if j + offset < len(label_seg) and label_seg[j + offset] >= 0:
                                label_seg[j] = label_seg[j + offset]
                                break

            label_seg = np.where(label_seg < 0, 0, label_seg)

            gsr_seg = eda[s_start:s_end] if eda is not None else None
            segments.append((ppg_seg, label_seg, gsr_seg))
    else:
        pad_epochs = target_epochs - n_epochs
        ppg_padded = np.pad(bvp, (0, pad_epochs * EPOCH_SAMPLES_64HZ), mode='constant')
        labels_padded = np.pad(epoch_labels, (0, pad_epochs),
                               mode='constant', constant_values=0)
        gsr_padded = np.pad(eda, (0, pad_epochs * EPOCH_SAMPLES_64HZ),
                            mode='constant') if eda is not None else None
        segments.append((ppg_padded, labels_padded, gsr_padded))

    return segments


class DREAMTDataset(Dataset):
    """PyTorch Dataset for DREAMT PPG sleep staging.

    Each sample is a fixed-length PPG sequence with per-epoch labels.
    """

    def __init__(self, data_dir, subject_ids, n_classes=4,
                 target_epochs=TARGET_EPOCHS, normalize=True, load_gsr=False):
        self.n_classes = n_classes
        self.normalize = normalize
        self.load_gsr = load_gsr
        self.samples = []  # List of (ppg, labels, sid[, gsr])

        for sid in subject_ids:
            csv_path = os.path.join(data_dir, f'{sid}_whole_df.csv')
            if not os.path.exists(csv_path):
                print(f"Warning: {csv_path} not found, skipping.")
                continue

            print(f"Loading {sid}...")
            bvp, stages, eda = load_dreamt_subject(csv_path, load_gsr=load_gsr)
            segments = process_subject(bvp, stages, n_classes=n_classes,
                                       target_epochs=target_epochs, eda=eda)

            for seg in segments:
                ppg_seg, label_seg, gsr_seg = seg
                self.samples.append((ppg_seg, label_seg, sid, gsr_seg))

        print(f"Loaded {len(self.samples)} sequences from "
              f"{len(subject_ids)} subjects ({n_classes}-class)"
              f"{' + GSR' if load_gsr else ''}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        ppg, labels, sid, gsr = self.samples[idx]

        if self.normalize:
            ppg = (ppg - ppg.mean()) / (ppg.std() + 1e-8)

        labels = np.clip(labels, 0, self.n_classes - 1)

        ppg_tensor = torch.from_numpy(ppg).float()
        label_tensor = torch.from_numpy(labels).long()

        if gsr is not None:
            gsr = (gsr - gsr.mean()) / (gsr.std() + 1e-8)  # normalize GSR
            gsr_tensor = torch.from_numpy(gsr).float()
            return ppg_tensor, label_tensor, sid, gsr_tensor

        return ppg_tensor, label_tensor, sid, None


def get_dreamt_subject_ids(data_dir):
    """Get all available subject IDs from the DREAMT data directory."""
    ids = []
    for fname in sorted(os.listdir(data_dir)):
        if fname.endswith('_whole_df.csv'):
            sid = fname.replace('_whole_df.csv', '')
            ids.append(sid)
    return ids


def create_loso_splits(data_dir, n_classes=4, target_epochs=TARGET_EPOCHS):
    """Create Leave-One-Subject-Out splits.

    Yields:
        (train_dataset, test_dataset, test_subject_id) for each fold
    """
    all_ids = get_dreamt_subject_ids(data_dir)
    print(f"Found {len(all_ids)} subjects for LOSO CV")

    for test_id in all_ids:
        train_ids = [s for s in all_ids if s != test_id]
        train_dataset = DREAMTDataset(
            data_dir, train_ids, n_classes=n_classes,
            target_epochs=target_epochs)
        test_dataset = DREAMTDataset(
            data_dir, [test_id], n_classes=n_classes,
            target_epochs=target_epochs)
        yield train_dataset, test_dataset, test_id


class SubsetDataset(Dataset):
    """A lightweight view into a pre-loaded DREAMTDataset by subject IDs."""

    def __init__(self, full_dataset, subject_ids):
        self.n_classes = full_dataset.n_classes
        self.normalize = full_dataset.normalize
        self.load_gsr = full_dataset.load_gsr
        subject_set = set(subject_ids)
        self.samples = [s for s in full_dataset.samples if s[2] in subject_set]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        ppg, labels, sid, gsr = self.samples[idx]
        if self.normalize:
            ppg = (ppg - ppg.mean()) / (ppg.std() + 1e-8)
        labels = np.clip(labels, 0, self.n_classes - 1)

        ppg_t = torch.from_numpy(ppg).float()
        label_t = torch.from_numpy(labels).long()

        if gsr is not None:
            gsr = (gsr - gsr.mean()) / (gsr.std() + 1e-8)
            gsr_t = torch.from_numpy(gsr).float()
            return ppg_t, label_t, sid, gsr_t

        return ppg_t, label_t, sid, None


def create_kfold_splits(data_dir, n_folds=5, n_classes=4,
                         target_epochs=TARGET_EPOCHS, seed=42, **kwargs):
    """Create K-Fold cross-validation splits (subject-level).

    Data is loaded ONCE, then split into lightweight views per fold.

    Yields:
        (train_dataset, test_dataset, fold_idx, test_subject_ids)
    """
    all_ids = get_dreamt_subject_ids(data_dir)
    rng = np.random.RandomState(seed)
    rng.shuffle(all_ids)

    # Load ALL data once
    print(f"Loading all {len(all_ids)} subjects (one-time)...")
    full_dataset = DREAMTDataset(
        data_dir, all_ids, n_classes=n_classes,
        target_epochs=target_epochs, normalize=False,
        load_gsr=kwargs.get('load_gsr', False))
    print(f"Data loaded: {len(full_dataset)} total sequences\n")

    fold_size = len(all_ids) // n_folds
    folds = []
    for i in range(n_folds):
        start = i * fold_size
        end = start + fold_size if i < n_folds - 1 else len(all_ids)
        folds.append(all_ids[start:end])

    for fold_idx in range(n_folds):
        test_ids = folds[fold_idx]
        train_ids = [s for i, fold in enumerate(folds) for s in fold if i != fold_idx]
        train_dataset = SubsetDataset(full_dataset, train_ids)
        test_dataset = SubsetDataset(full_dataset, test_ids)
        yield train_dataset, test_dataset, fold_idx, test_ids


def split_subject_ids(subject_ids, val_ratio=0.2, seed=42):
    """Split subject IDs into train/validation subject lists."""
    subject_ids = list(subject_ids)
    if len(subject_ids) < 2:
        raise ValueError("Need at least 2 subjects to create train/validation splits.")
    if not 0.0 < val_ratio < 1.0:
        raise ValueError(f"val_ratio must be between 0 and 1, got {val_ratio}.")

    rng = np.random.RandomState(seed)
    shuffled_ids = subject_ids.copy()
    rng.shuffle(shuffled_ids)

    n_val = int(round(len(shuffled_ids) * val_ratio))
    n_val = max(1, n_val)
    n_val = min(len(shuffled_ids) - 1, n_val)

    val_ids = shuffled_ids[:n_val]
    train_ids = shuffled_ids[n_val:]
    return train_ids, val_ids


def create_strict_kfold_splits(data_dir, n_folds=5, n_classes=4,
                               target_epochs=TARGET_EPOCHS, seed=42,
                               val_ratio=0.2, **kwargs):
    """Create strict subject-level train/validation/test splits for each fold.

    The outer fold's held-out subjects are used only for the final test
    evaluation. A subject-wise validation split is drawn from the remaining
    training subjects for model selection and early stopping.

    Yields:
        (
            train_dataset, val_dataset, test_dataset,
            fold_idx, split_info
        )
    """
    all_ids = get_dreamt_subject_ids(data_dir)
    rng = np.random.RandomState(seed)
    rng.shuffle(all_ids)

    print(f"Loading all {len(all_ids)} subjects (one-time)...")
    full_dataset = DREAMTDataset(
        data_dir, all_ids, n_classes=n_classes,
        target_epochs=target_epochs, normalize=False,
        load_gsr=kwargs.get('load_gsr', False))
    print(f"Data loaded: {len(full_dataset)} total sequences\n")

    fold_size = len(all_ids) // n_folds
    folds = []
    for i in range(n_folds):
        start = i * fold_size
        end = start + fold_size if i < n_folds - 1 else len(all_ids)
        folds.append(all_ids[start:end])

    for fold_idx in range(n_folds):
        test_ids = folds[fold_idx]
        outer_train_ids = [
            sid
            for idx, fold in enumerate(folds)
            for sid in fold
            if idx != fold_idx
        ]
        train_ids, val_ids = split_subject_ids(
            outer_train_ids,
            val_ratio=val_ratio,
            seed=seed + fold_idx * 9973,
        )

        train_dataset = SubsetDataset(full_dataset, train_ids)
        val_dataset = SubsetDataset(full_dataset, val_ids)
        test_dataset = SubsetDataset(full_dataset, test_ids)

        split_info = {
            'train_ids': train_ids,
            'val_ids': val_ids,
            'test_ids': test_ids,
            'n_train_subjects': len(train_ids),
            'n_val_subjects': len(val_ids),
            'n_test_subjects': len(test_ids),
            'n_train_sequences': len(train_dataset),
            'n_val_sequences': len(val_dataset),
            'n_test_sequences': len(test_dataset),
            'val_ratio': val_ratio,
        }
        yield train_dataset, val_dataset, test_dataset, fold_idx, split_info


if __name__ == '__main__':
    import sys

    data_dir = r'E:\GraduateProject\Wav2SleepPPG__more\dreamt\data'
    ids = get_dreamt_subject_ids(data_dir)
    print(f"Available subjects: {len(ids)}")
    print(f"First 5: {ids[:5]}")

    # Quick test: load one subject
    ds = DREAMTDataset(data_dir, [ids[0]], n_classes=4)
    if len(ds) > 0:
        ppg, labels, sid, _ = ds[0]
        print(f"\nSample shape: PPG={ppg.shape}, Labels={labels.shape}, SID={sid}")
        print(f"Label distribution: {np.bincount(labels.numpy(), minlength=4)}")
