from pathlib import Path
from collections import defaultdict
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
TEST_DIR = ROOT / "dataset" / "tyre" / "test"

MODELS = {
    "YOLOv8n-cls (28 Nov)": ROOT / "trained_models/tyre/run_20261128_093837/train/weights/best.pt",
    "YOLO26n-cls (30 Nov)": ROOT / "trained_models/tyre/run_20261130_060400/train/weights/best.pt",
}

CLASSES = ["good", "defective"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def normalize_class(name):
    name = str(name).strip().lower()

    aliases = {
        "good": "good",
        "ok": "good",
        "defective": "defective",
        "defect": "defective",
        "ng": "defective",
        "bad": "defective",
    }

    if name not in aliases:
        raise ValueError(f"Unexpected model class: {name}")

    return aliases[name]


def evaluate_model(model_name, model_path):
    print("\n" + "=" * 70)
    print(f"EVALUATING: {model_name}")
    print("=" * 70)

    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    model = YOLO(str(model_path))
    print("Model classes:", model.names)

    images = []
    for class_name in CLASSES:
        class_dir = TEST_DIR / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(class_dir)

        images.extend(
            (image_path, class_name)
            for image_path in sorted(class_dir.iterdir())
            if image_path.is_file()
            and image_path.suffix.lower() in IMAGE_EXTENSIONS
        )

    if not images:
        raise RuntimeError("No test images found.")

    matrix = {
        actual: {predicted: 0 for predicted in CLASSES}
        for actual in CLASSES
    }

    correct = 0
    total = 0

    for start in range(0, len(images), 16):
        batch = images[start:start + 16]
        paths = [str(path) for path, _ in batch]

        predictions = model.predict(
            source=paths,
            imgsz=224,
            batch=16,
            verbose=False,
        )

        if len(predictions) != len(batch):
            raise RuntimeError("Prediction count does not match image count.")

        for (image_path, actual), result in zip(batch, predictions):
            if result.probs is None:
                raise RuntimeError(f"No classification probabilities: {image_path}")

            class_index = int(result.probs.top1)
            predicted_name = model.names[class_index]
            predicted = normalize_class(predicted_name)

            matrix[actual][predicted] += 1
            total += 1

            if actual == predicted:
                correct += 1

    print(f"\nTotal test images: {total}")
    print(f"Correct predictions: {correct}")
    print(f"Accuracy: {correct / total:.4%}")

    print("\nConfusion matrix (actual rows, predicted columns)")
    print(f"{'Actual':<15}{'Good':>12}{'Defective':>12}")

    for actual in CLASSES:
        print(
            f"{actual:<15}"
            f"{matrix[actual]['good']:>12}"
            f"{matrix[actual]['defective']:>12}"
        )

    print("\nPer-class metrics:")

    for class_name in CLASSES:
        tp = matrix[class_name][class_name]
        fp = sum(
            matrix[other][class_name]
            for other in CLASSES if other != class_name
        )
        fn = sum(
            matrix[class_name][other]
            for other in CLASSES if other != class_name
        )

        precision = tp / (tp + fp) if tp + fp else 0
        recall = tp / (tp + fn) if tp + fn else 0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )

        print(
            f"{class_name:<12} "
            f"Precision: {precision:.4f} | "
            f"Recall: {recall:.4f} | "
            f"F1: {f1:.4f}"
        )

    false_acceptances = matrix["defective"]["good"]
    print(
        "\nDefective tyres incorrectly classified as GOOD:",
        false_acceptances,
        "out of",
        sum(matrix["defective"].values()),
    )


def main():
    print("TYRE CLASSIFICATION: INDEPENDENT TEST EVALUATION")
    print("Test dataset:", TEST_DIR)

    for model_name, model_path in MODELS.items():
        evaluate_model(model_name, model_path)


if __name__ == "__main__":
    main()
