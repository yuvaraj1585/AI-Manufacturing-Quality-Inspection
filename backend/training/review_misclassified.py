
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]

CSV = ROOT / "trained_models/tyre/run_20261203_153555/evaluation/predictions.csv"
TEST_DIR = ROOT / "dataset/tyre/test"
OUTPUT = ROOT / "trained_models/tyre/run_20261203_153555/evaluation/misclassified_contact_sheet.png"

df = pd.read_csv(CSV)
errors = df[df["correct"] == False].copy()

if len(errors) == 0:
    raise ValueError("No incorrect predictions found.")

fig, axes = plt.subplots(5, 2, figsize=(13, 22))
axes = axes.flatten()

for ax, (_, row) in zip(axes, errors.iterrows()):
    image_path = TEST_DIR / row["actual_class"] / row["filename"]

    with Image.open(image_path) as img:
        ax.imshow(img.convert("RGB"))

    ax.set_title(
        f"{row['filename']}\n"
        f"Actual: {row['actual_class']} | "
        f"Predicted: {row['predicted_class']}\n"
        f"Confidence: {row['confidence']:.2%}",
        fontsize=10
    )
    ax.axis("off")

for ax in axes[len(errors):]:
    ax.axis("off")

fig.suptitle("Incorrect Tyre Classification Predictions", fontsize=16)
fig.tight_layout()
fig.savefig(OUTPUT, dpi=150, bbox_inches="tight")
plt.close(fig)

print(f"Images reviewed: {len(errors)}")
print(f"Contact sheet saved: {OUTPUT}")
