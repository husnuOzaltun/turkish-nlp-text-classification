"""
Model Evaluation Module

Evaluation metrics, confusion matrix, and reporting for classification tasks.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
from typing import Dict, Any, Optional


def evaluate_model(y_true, y_pred) -> Dict[str, float]:
    """
    Compute standard classification metrics.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.

    Returns:
        Dictionary of metric name -> value.
    """
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision_macro': precision_score(y_true, y_pred, average='macro', zero_division=0),
        'recall_macro': recall_score(y_true, y_pred, average='macro', zero_division=0),
        'f1_macro': f1_score(y_true, y_pred, average='macro', zero_division=0),
        'precision_weighted': precision_score(y_true, y_pred, average='weighted', zero_division=0),
        'recall_weighted': recall_score(y_true, y_pred, average='weighted', zero_division=0),
        'f1_weighted': f1_score(y_true, y_pred, average='weighted', zero_division=0),
    }


def generate_report(y_true, y_pred) -> str:
    """Generate sklearn classification report as string."""
    return classification_report(y_true, y_pred, zero_division=0)


def plot_confusion_matrix(
    y_true,
    y_pred,
    labels: Optional[list] = None,
    title: str = 'Confusion Matrix',
    save_path: Optional[str] = None,
    figsize: tuple = (10, 8),
):
    """
    Plot and optionally save a confusion matrix heatmap.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        labels: List of class labels for axis ticks.
        title: Plot title.
        save_path: If provided, save figure to this path.
        figsize: Figure size tuple.
    """
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=labels or sorted(set(y_true)),
        yticklabels=labels or sorted(set(y_true)),
        ax=ax,
    )
    ax.set_xlabel('Predicted', fontsize=12)
    ax.set_ylabel('Actual', fontsize=12)
    ax.set_title(title, fontsize=14)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'Confusion matrix saved to {save_path}')

    plt.show()


def plot_model_comparison(
    results: Dict[str, Dict[str, Any]],
    metric: str = 'f1_macro',
    save_path: Optional[str] = None,
):
    """
    Bar chart comparing multiple models on a given metric.

    Args:
        results: Dictionary from train_pipeline output.
        metric: Metric key to compare.
        save_path: If provided, save figure to this path.
    """
    names = list(results.keys())
    scores = [results[n]['test_metrics'][metric] for n in names]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.barh(names, scores, color=['#2196F3', '#4CAF50', '#FF9800', '#9C27B0'])

    for bar, score in zip(bars, scores):
        ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height() / 2,
                f'{score:.4f}', va='center', fontsize=11)

    ax.set_xlabel(metric.replace('_', ' ').title(), fontsize=12)
    ax.set_title(f'Model Comparison: {metric.replace("_", " ").title()}', fontsize=14)
    ax.set_xlim(0, 1.0)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f'Comparison chart saved to {save_path}')

    plt.show()
