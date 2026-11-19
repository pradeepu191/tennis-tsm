"""Trimmed-stroke classification on the held-out subjects.

Reports accuracy, macro-F1, per-class recall, and a confusion matrix, then appends a row
to results/runs.csv.
"""
import argparse

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score


def metrics(y_true, y_pred, num_classes):
    labels = list(range(num_classes))
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "per_class_recall": recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0).tolist(),
        "confusion": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--split", default="test")
    parser.parse_args()
    # TODO (Collin, Deepu, days 4-8): run the model over StrokeClips(cfg, split), call metrics(),
    # write results/<name>_confusion.json and append to results/runs.csv.
    raise NotImplementedError


if __name__ == "__main__":
    main()
