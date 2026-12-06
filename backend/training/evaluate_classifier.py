
from __future__ import annotations

import argparse
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def _find_latest_model(product_slug: str) -> Path | None:
    prod_dir = PROJECT_ROOT / "trained_models" / product_slug
    if not prod_dir.is_dir():
        return None
    candidates = sorted(prod_dir.glob("run_*/train/weights/best.pt"))
    return candidates[-1] if candidates else None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained YOLO classification model on a test split.")
    parser.add_argument("--product", default="tyre", help="Product slug under dataset/ and trained_models/")
    parser.add_argument("--model", default=None, help="Path to trained best.pt weights (defaults to latest run)")
    parser.add_argument("--test-dir", default=None, help="Path to test split directory (defaults to dataset/<product>/test)")
    parser.add_argument("--output-dir", default=None, help="Output folder for evaluation artifacts")
    parser.add_argument("--classes", nargs="+", default=None, help="Optional ordered class names")
    return parser.parse_args()


def main():
    args = parse_args()
    model_path = Path(args.model) if args.model else _find_latest_model(args.product)
    if not model_path:
        raise FileNotFoundError(
            f"No trained weights found for product '{args.product}'. Pass --model /path/to/best.pt."
        )
    test_dir = Path(args.test_dir) if args.test_dir else (PROJECT_ROOT / "dataset" / args.product / "test")
    if args.output_dir:
        output_dir = Path(args.output_dir)
    elif model_path.parent.name == "weights" and model_path.parent.parent.name == "train":
        output_dir = model_path.parent.parent.parent / "evaluation"
    else:
        output_dir = PROJECT_ROOT / "reports" / f"{args.product}_evaluation"

    print("=" * 65)
    print(f"{args.product.upper()} CLASSIFIER - INDEPENDENT TEST EVALUATION")
    print("=" * 65)

    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")

    if not test_dir.is_dir():
        raise FileNotFoundError(f"Test dataset not found: {test_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    class_names = args.classes or sorted(
        d.name for d in test_dir.iterdir() if d.is_dir() and not d.name.startswith(".")
    )
    if len(class_names) < 2:
        raise ValueError(f"Expected at least 2 class folders under {test_dir}, found: {class_names}")

    image_paths = []
    actual_labels = []

    for class_name in class_names:
        class_dir = test_dir / class_name

        if not class_dir.is_dir():
            raise FileNotFoundError(f"Missing class directory: {class_dir}")

        files = sorted(
            p for p in class_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )

        for image_path in files:
            image_paths.append(image_path)
            actual_labels.append(class_name)

    if not image_paths:
        raise ValueError(f"No test images found under {test_dir}")

    print(f"\nTest images found: {len(image_paths)}")
    for cls_name in class_names:
        print(f"  {cls_name}: {actual_labels.count(cls_name)}")

    print("\nLoading trained model...")
    import matplotlib.pyplot as plt
    import pandas as pd
    import torch
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        precision_recall_fscore_support,
    )
    from ultralytics import YOLO

    model = YOLO(str(model_path))

    predicted_labels = []
    confidences = []
    prediction_rows = []

    print("\nEvaluating test images...")

    for index, (image_path, actual) in enumerate(
        zip(image_paths, actual_labels), start=1
    ):
        result = model.predict(
            source=str(image_path),
            verbose=False,
            device=0 if torch.cuda.is_available() else "cpu",
        )[0]

        probabilities = result.probs
        predicted_index = int(probabilities.top1)
        predicted_class = model.names[predicted_index]
        confidence = float(probabilities.top1conf.item())

        predicted_labels.append(predicted_class)
        confidences.append(confidence)

        prediction_rows.append({
            "filename": image_path.name,
            "actual_class": actual,
            "predicted_class": predicted_class,
            "confidence": confidence,
            "correct": actual == predicted_class,
        })

        if index % 10 == 0 or index == len(image_paths):
            print(f"Processed {index}/{len(image_paths)}")

    accuracy = accuracy_score(actual_labels, predicted_labels)

    matrix = confusion_matrix(
        actual_labels,
        predicted_labels,
        labels=class_names,
    )

    report = classification_report(
        actual_labels,
        predicted_labels,
        labels=class_names,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    text_report = classification_report(
        actual_labels,
        predicted_labels,
        labels=class_names,
        target_names=class_names,
        zero_division=0,
    )

    precision_recall_fscore_support(
        actual_labels,
        predicted_labels,
        labels=class_names,
        zero_division=0,
    )

    false_positives = []
    false_negatives = []

    for row in prediction_rows:
        if row["actual_class"] == "good" and row["predicted_class"] != "good":
            false_positives.append(row["filename"])

        if row["actual_class"] != "good" and row["predicted_class"] == "good":
            false_negatives.append(row["filename"])

    # Save individual predictions.
    predictions_path = output_dir / "predictions.csv"
    pd.DataFrame(prediction_rows).to_csv(
        predictions_path, index=False
    )

    # Save confusion matrix CSV.
    matrix_df = pd.DataFrame(
        matrix,
        index=[f"Actual_{name}" for name in class_names],
        columns=[f"Predicted_{name}" for name in class_names],
    )
    matrix_path = output_dir / "confusion_matrix.csv"
    matrix_df.to_csv(matrix_path)

    # Save confusion matrix image.
    fig, ax = plt.subplots(figsize=(7, 6))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set(
        xticks=range(len(class_names)),
        yticks=range(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted class",
        ylabel="Actual class",
        title=f"{args.product.title()} Classifier - Test Confusion Matrix",
    )

    for row in range(len(class_names)):
        for col in range(len(class_names)):
            ax.text(
                col, row, str(matrix[row, col]),
                ha="center", va="center", fontsize=14
            )

    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    # Save classification report.
    (output_dir / "classification_report.txt").write_text(
        text_report, encoding="utf-8"
    )

    results = {
        "model_path": str(model_path),
        "test_dataset": str(test_dir),
        "total_images_evaluated": len(image_paths),
        "class_names": class_names,
        "class_counts": {
            name: actual_labels.count(name) for name in class_names
        },
        "test_accuracy": float(accuracy),
        "test_accuracy_percentage": round(accuracy * 100, 4),
        "confusion_matrix": {
            "orientation": "Rows = actual classes; columns = predicted classes",
            "labels": class_names,
            "values": matrix.tolist(),
        },
        "classification_report": report,
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "false_positives_good_predicted_defective": len(false_positives),
        "false_negatives_defective_predicted_good": len(false_negatives),
        "false_positive_files": false_positives,
        "false_negative_files": false_negatives,
    }

    results_path = output_dir / "evaluation_results.json"
    results_path.write_text(
        json.dumps(results, indent=4),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("EVALUATION COMPLETED")
    print("=" * 65)
    print(f"Images evaluated: {len(image_paths)}")
    print(f"Test accuracy: {accuracy * 100:.2f}%")
    print(f"Macro F1-score: {results['macro_f1']:.4f}")

    print("\nConfusion Matrix")
    print("Rows = Actual | Columns = Predicted")
    print(matrix_df.to_string())

    print("\nClassification Report")
    print(text_report)

    print(f"False positives: {len(false_positives)}")
    print(f"False negatives: {len(false_negatives)}")

    print(f"\nResults saved to:\n{output_dir}")
    print("\nGenerated files:")
    for file in sorted(output_dir.iterdir()):
        print(f" - {file.name}")


if __name__ == "__main__":
    main()
