"""Publication-style plotting utilities for MySleepNet experiments."""

import math
import os

import numpy as np

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


PALETTE = {
    'navy': '#18314F',
    'teal': '#2E7D73',
    'gold': '#D39C31',
    'coral': '#D96C4F',
    'sand': '#F2E8D5',
    'slate': '#5A6872',
    'ink': '#1E2329',
    'mist': '#EEF1F4',
}

CMAP = LinearSegmentedColormap.from_list(
    'mysleepnet_heat',
    [PALETTE['sand'], '#C9D7D2', PALETTE['teal'], PALETTE['navy']],
)


def set_publication_style():
    plt.rcParams.update({
        'figure.dpi': 180,
        'savefig.dpi': 300,
        'figure.facecolor': 'white',
        'axes.facecolor': 'white',
        'axes.edgecolor': '#D6DCE3',
        'axes.linewidth': 0.9,
        'axes.titlesize': 14,
        'axes.titleweight': 'bold',
        'axes.labelsize': 11,
        'axes.labelcolor': PALETTE['ink'],
        'xtick.labelsize': 9,
        'ytick.labelsize': 9,
        'xtick.color': PALETTE['ink'],
        'ytick.color': PALETTE['ink'],
        'grid.color': '#DDE3E8',
        'grid.alpha': 0.9,
        'grid.linestyle': '-',
        'grid.linewidth': 0.8,
        'legend.frameon': False,
        'legend.fontsize': 9,
        'font.family': 'DejaVu Serif',
        'text.color': PALETTE['ink'],
    })


def save_figure(fig, output_root):
    saved_paths = []
    for ext in ('png', 'pdf'):
        path = f"{output_root}.{ext}"
        fig.savefig(path, bbox_inches='tight')
        saved_paths.append(path)
    plt.close(fig)
    return saved_paths


def plot_training_curves(summary, figures_dir):
    fold_results = summary['fold_results']
    n_folds = len(fold_results)
    fig, axes = plt.subplots(
        n_folds,
        2,
        figsize=(15, max(4.2 * n_folds, 6.5)),
        constrained_layout=True,
    )
    if n_folds == 1:
        axes = np.array([axes])

    for row_idx, fold in enumerate(fold_results):
        history = fold['history']
        epochs = [entry['epoch'] for entry in history]
        loss_ax = axes[row_idx, 0]
        metric_ax = axes[row_idx, 1]

        loss_ax.plot(epochs, [entry['train_loss'] for entry in history],
                     color=PALETTE['navy'], linewidth=2.2, label='Train loss')
        loss_ax.plot(epochs, [entry['val_loss'] for entry in history],
                     color=PALETTE['coral'], linewidth=2.2, label='Validation loss')
        if summary['use_gsr']:
            loss_ax.plot(
                epochs,
                [entry['train_gsr_aux_loss'] for entry in history],
                color=PALETTE['gold'],
                linewidth=1.5,
                linestyle='--',
                label='Train GSR aux',
            )
        loss_ax.axvline(
            fold['best_epoch'],
            color=PALETTE['slate'],
            linewidth=1.2,
            linestyle=':',
        )
        loss_ax.set_title(f"Fold {fold['fold'] + 1} Loss Landscape")
        loss_ax.set_xlabel('Epoch')
        loss_ax.set_ylabel('Loss')
        loss_ax.grid(True)
        loss_ax.legend(loc='upper right')

        metric_ax.plot(epochs, [entry['val_accuracy'] for entry in history],
                       color=PALETTE['teal'], linewidth=2.0, label='Val accuracy')
        metric_ax.plot(epochs, [entry['val_kappa'] for entry in history],
                       color=PALETTE['navy'], linewidth=2.0, label='Val kappa')
        metric_ax.plot(epochs, [entry['val_macro_f1'] for entry in history],
                       color=PALETTE['gold'], linewidth=2.0, label='Val macro F1')
        metric_ax.scatter(
            [fold['best_epoch']],
            [fold['best_val_result_at_selection']['kappa']],
            color=PALETTE['coral'],
            s=36,
            zorder=3,
            label='Selected epoch',
        )
        metric_ax.set_title(f"Fold {fold['fold'] + 1} Validation Metrics")
        metric_ax.set_xlabel('Epoch')
        metric_ax.set_ylabel('Metric value')
        metric_ax.set_ylim(0.0, 1.0)
        metric_ax.grid(True)
        metric_ax.legend(loc='lower right')

    fig.suptitle(
        f"MySleepNet Training Dynamics: {summary['variant']} ({summary['n_classes']}-class)",
        fontsize=17,
        fontweight='bold',
    )
    return save_figure(fig, os.path.join(figures_dir, 'training_curves'))


def _draw_confusion_matrix(ax, matrix, class_names, title):
    matrix = np.array(matrix, dtype=float)
    row_sums = matrix.sum(axis=1, keepdims=True)
    normalized = np.divide(matrix, row_sums, out=np.zeros_like(matrix), where=row_sums > 0)

    image = ax.imshow(normalized, cmap=CMAP, vmin=0.0, vmax=1.0)
    ax.set_title(title)
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=20, ha='right')
    ax.set_yticklabels(class_names)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')

    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            value = normalized[row, col]
            count = int(matrix[row, col])
            text_color = 'white' if value > 0.5 else PALETTE['ink']
            ax.text(
                col,
                row,
                f"{value * 100:.1f}%\n{count}",
                ha='center',
                va='center',
                fontsize=8,
                color=text_color,
            )
    return image


def plot_fold_confusions(summary, figures_dir):
    fold_results = summary['fold_results']
    class_names = summary['class_names']
    n_folds = len(fold_results)
    ncols = 2
    nrows = math.ceil(n_folds / ncols)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(12, max(4.8 * nrows, 5.0)),
        constrained_layout=True,
    )
    axes = np.atleast_1d(axes).reshape(nrows, ncols)
    last_image = None

    for idx, fold in enumerate(fold_results):
        ax = axes[idx // ncols, idx % ncols]
        last_image = _draw_confusion_matrix(
            ax,
            fold['test_result']['confusion_matrix'],
            class_names,
            f"Fold {fold['fold'] + 1} Test Confusion",
        )
        ax.text(
            0.02,
            -0.28,
            (
                f"Acc={fold['test_result']['accuracy']:.3f}  "
                f"Kappa={fold['test_result']['kappa']:.3f}  "
                f"F1={fold['test_result']['macro_f1']:.3f}"
            ),
            transform=ax.transAxes,
            fontsize=8.5,
            color=PALETTE['slate'],
        )

    for idx in range(n_folds, nrows * ncols):
        axes[idx // ncols, idx % ncols].axis('off')

    if last_image is not None:
        cbar = fig.colorbar(last_image, ax=axes.ravel().tolist(), shrink=0.82, pad=0.02)
        cbar.set_label('Row-normalized proportion')

    fig.suptitle('Per-fold Test Confusion Matrices', fontsize=17, fontweight='bold')
    return save_figure(fig, os.path.join(figures_dir, 'fold_confusion_matrices'))


def plot_overall_confusion(summary, figures_dir):
    fig, ax = plt.subplots(figsize=(7.6, 6.4), constrained_layout=True)
    image = _draw_confusion_matrix(
        ax,
        summary['overall_test_confusion_matrix'],
        summary['class_names'],
        'Overall Test Confusion Matrix',
    )
    cbar = fig.colorbar(image, ax=ax, shrink=0.88, pad=0.02)
    cbar.set_label('Row-normalized proportion')
    return save_figure(fig, os.path.join(figures_dir, 'overall_confusion_matrix'))


def plot_metric_distribution(summary, figures_dir):
    metric_specs = [
        ('accuracy', 'Accuracy', PALETTE['teal']),
        ('kappa', "Cohen's Kappa", PALETTE['navy']),
        ('macro_f1', 'Macro F1', PALETTE['gold']),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8), constrained_layout=True)
    folds = np.arange(1, len(summary['fold_results']) + 1)

    for ax, (metric_key, label, color) in zip(axes, metric_specs):
        values = [fold['test_result'][metric_key] for fold in summary['fold_results']]
        mean_value = summary[f'test_{metric_key}_mean']
        std_value = summary[f'test_{metric_key}_std']

        ax.bar(folds, values, color=color, alpha=0.86, width=0.62)
        ax.axhline(mean_value, color=PALETTE['coral'], linewidth=2.2, label='Mean')
        ax.axhspan(mean_value - std_value, mean_value + std_value,
                   color=PALETTE['coral'], alpha=0.12, label='Mean +/- std')
        ax.scatter(folds, values, color=PALETTE['ink'], s=22, zorder=3)
        ax.set_title(label)
        ax.set_xlabel('Fold')
        ax.set_ylabel('Score')
        ax.set_xticks(folds)
        ax.set_ylim(0.0, 1.0)
        ax.grid(True, axis='y')
        ax.legend(loc='lower right')

    fig.suptitle('Test-set Stability Across Outer Folds', fontsize=17, fontweight='bold')
    return save_figure(fig, os.path.join(figures_dir, 'metric_distribution'))


def plot_per_class_metrics(summary, figures_dir):
    class_names = summary['class_names']
    metric_groups = [
        ('per_class_precision', 'Precision', PALETTE['teal']),
        ('per_class_recall', 'Recall', PALETTE['coral']),
        ('per_class_f1', 'F1', PALETTE['navy']),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)
    x = np.arange(len(class_names))

    for ax, (metric_key, title, color) in zip(axes, metric_groups):
        values_by_fold = np.array([
            [fold['test_result'][metric_key][class_name] for class_name in class_names]
            for fold in summary['fold_results']
        ])
        means = values_by_fold.mean(axis=0)
        stds = values_by_fold.std(axis=0)

        ax.bar(x, means, yerr=stds, color=color, alpha=0.88, capsize=4)
        for fold_idx, fold_values in enumerate(values_by_fold):
            ax.plot(x, fold_values, color=PALETTE['slate'], alpha=0.35, linewidth=1.0)
        ax.set_title(f"Per-class {title}")
        ax.set_xticks(x)
        ax.set_xticklabels(class_names)
        ax.set_ylim(0.0, 1.0)
        ax.set_ylabel(title)
        ax.grid(True, axis='y')

    fig.suptitle('Per-class Test Metrics', fontsize=17, fontweight='bold')
    return save_figure(fig, os.path.join(figures_dir, 'per_class_metrics'))


def plot_split_overview(summary, figures_dir):
    fold_labels = [f"Fold {fold['fold'] + 1}" for fold in summary['fold_results']]
    x = np.arange(len(fold_labels))
    width = 0.24

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8), constrained_layout=True)

    subject_counts = np.array([
        [
            fold['split_info']['n_train_subjects'],
            fold['split_info']['n_val_subjects'],
            fold['split_info']['n_test_subjects'],
        ]
        for fold in summary['fold_results']
    ])
    sequence_counts = np.array([
        [
            fold['split_info']['n_train_sequences'],
            fold['split_info']['n_val_sequences'],
            fold['split_info']['n_test_sequences'],
        ]
        for fold in summary['fold_results']
    ])

    labels = ['Train', 'Validation', 'Test']
    colors = [PALETTE['navy'], PALETTE['gold'], PALETTE['coral']]

    for idx, (label, color) in enumerate(zip(labels, colors)):
        axes[0].bar(x + (idx - 1) * width, subject_counts[:, idx], width=width, color=color, label=label)
        axes[1].bar(x + (idx - 1) * width, sequence_counts[:, idx], width=width, color=color, label=label)

    axes[0].set_title('Subject Counts per Fold')
    axes[1].set_title('Sequence Counts per Fold')
    for ax, ylabel in zip(axes, ['Subjects', 'Sequences']):
        ax.set_xticks(x)
        ax.set_xticklabels(fold_labels)
        ax.set_ylabel(ylabel)
        ax.grid(True, axis='y')
        ax.legend(loc='upper right')

    fig.suptitle('Strict Split Overview', fontsize=17, fontweight='bold')
    return save_figure(fig, os.path.join(figures_dir, 'split_overview'))


def plot_epoch_selection(summary, figures_dir):
    folds = np.arange(1, len(summary['fold_results']) + 1)
    best_epochs = [fold['best_epoch'] for fold in summary['fold_results']]
    val_kappas = [fold['val_result']['kappa'] for fold in summary['fold_results']]
    test_kappas = [fold['test_result']['kappa'] for fold in summary['fold_results']]

    fig, ax1 = plt.subplots(figsize=(12.5, 4.8), constrained_layout=True)
    ax1.bar(folds, best_epochs, color=PALETTE['gold'], alpha=0.88, width=0.62, label='Best epoch')
    ax1.set_xlabel('Fold')
    ax1.set_ylabel('Selected epoch')
    ax1.set_xticks(folds)
    ax1.grid(True, axis='y')

    ax2 = ax1.twinx()
    ax2.plot(folds, val_kappas, color=PALETTE['navy'], marker='o', linewidth=2.1, label='Validation kappa')
    ax2.plot(folds, test_kappas, color=PALETTE['coral'], marker='s', linewidth=2.1, label='Test kappa')
    ax2.set_ylabel('Kappa')
    ax2.set_ylim(0.0, 1.0)

    handles_1, labels_1 = ax1.get_legend_handles_labels()
    handles_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(handles_1 + handles_2, labels_1 + labels_2, loc='upper left')
    fig.suptitle('Model Selection Behavior Across Folds', fontsize=17, fontweight='bold')
    return save_figure(fig, os.path.join(figures_dir, 'model_selection'))


def generate_run_visualizations(summary, run_dir):
    """Generate a suite of publication-style figures for a single experiment."""
    set_publication_style()
    figures_dir = os.path.join(run_dir, 'figures')
    os.makedirs(figures_dir, exist_ok=True)

    saved_paths = []
    for plot_fn in (
        plot_training_curves,
        plot_fold_confusions,
        plot_overall_confusion,
        plot_metric_distribution,
        plot_per_class_metrics,
        plot_split_overview,
        plot_epoch_selection,
    ):
        saved_paths.extend(plot_fn(summary, figures_dir))
    return saved_paths
