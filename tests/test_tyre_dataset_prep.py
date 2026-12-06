from __future__ import annotations

import csv
import io
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from backend.services.tyre_dataset_prep import prepare_tyre_dataset


def _png_bytes(seed_idx: int, is_defective: bool, size: tuple[int, int] = (48, 48)) -> bytes:
    img = Image.new("RGB", size, (40, 180, 90) if not is_defective else (200, 50, 40))
    draw = ImageDraw.Draw(img)
    x0 = (seed_idx * 3) % 30
    y0 = (seed_idx * 5) % 30
    draw.rectangle([x0, y0, x0 + 12, y0 + 10], fill=(seed_idx * 23 % 255, 255, 255))
    draw.line([0, seed_idx * 4 % 48, 47, (seed_idx * 7) % 48], fill=(0, 0, 0), width=2)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_tyre_dataset_prep_end_to_end_and_progress(tmp_path, settings):
    source = tmp_path / "Tyre dataset"
    good_dir = source / "good"
    defective_dir = source / "defective"
    good_dir.mkdir(parents=True)
    defective_dir.mkdir(parents=True)

    # 10 distinct good images + 1 exact duplicate of g_0
    for i in range(10):
        (good_dir / f"g_{i}.png").write_bytes(_png_bytes(i + 1, is_defective=False))
    (good_dir / "g_dup.png").write_bytes(_png_bytes(1, is_defective=False))

    # 10 distinct defective images + 1 corrupt image + 1 unsupported text file
    for i in range(10):
        (defective_dir / f"d_{i}.png").write_bytes(_png_bytes(i + 20, is_defective=True))
    (defective_dir / "corrupt.png").write_bytes(b"not-a-valid-png")
    (defective_dir / "notes.txt").write_text("ignore me", encoding="utf-8")

    messages: list[str] = []
    target = tmp_path / "dataset" / "tyre"
    report = prepare_tyre_dataset(source, target, settings=settings, seed=42, progress=messages.append)

    # Progress messages emitted for all 4 stages
    joined = "\n".join(messages)
    assert "[1/4]" in joined
    assert "[2/4] & [3/4]" in joined
    assert "[4/4]" in joined
    assert "Dataset preparation completed successfully." in joined

    val = report["step3_validation"]
    spl = report["step4_split"]

    assert val["total_scanned"] == 23
    assert val["valid_images"] == 21
    assert val["invalid_images"] == 2
    assert val["good_images"] == 11
    assert val["defective_images"] == 10
    assert val["exact_duplicate_groups"] >= 1

    # Directory structure exists
    for stage in ("original", "train", "val", "test"):
        for cat in ("good", "defective"):
            assert (target / stage / cat).is_dir()

    # Leakage-safe and stratified (~70/20/10)
    assert spl["leaking_duplicate_groups"] == 0
    assert spl["both_classes_present_in_all_splits"] is True
    assert spl["total_split_images"] == 21
    assert spl["split_counts"]["train"]["total"] >= 13
    assert spl["split_counts"]["val"]["total"] >= 4
    assert spl["split_counts"]["test"]["total"] >= 2

    # CSV exists and matches count
    csv_path = Path(spl["csv_path"])
    assert csv_path.is_file()
    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 21

    # Exact duplicate g_0.png and g_dup.png must be in the same split
    by_name = {r["filename"]: r["split"] for r in rows}
    assert by_name["g_0.png"] == by_name["g_dup.png"]

    # Overwrite protection blocks re-running without overwrite=True
    with pytest.raises(FileExistsError):
        prepare_tyre_dataset(source, target, settings=settings, seed=42, overwrite=False)

    # Reports created
    assert (target / "dataset_preparation_report.md").is_file()
    assert (target / "dataset_preparation_report.json").is_file()
    assert report["ready_for_training"] is True


def test_tyre_dataset_missing_or_empty_source_errors(tmp_path, settings):
    missing = tmp_path / "does_not_exist"
    target = tmp_path / "out"
    with pytest.raises(FileNotFoundError):
        prepare_tyre_dataset(missing, target, settings=settings)

    empty_src = tmp_path / "empty_src"
    (empty_src / "good").mkdir(parents=True)
    (empty_src / "defective").mkdir(parents=True)
    with pytest.raises(ValueError, match="empty"):
        prepare_tyre_dataset(empty_src, target, settings=settings)
