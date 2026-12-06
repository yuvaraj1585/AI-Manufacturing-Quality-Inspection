"""Leakage-safe train/validation/test split *planning*.

Nothing is copied or moved yet; this produces a deterministic plan that the training stage will
use. Images are grouped so that photos of the same physical sample can never land in different
splits:

* images sharing a ``sample_id`` form one group, and
* images with byte-identical content (same SHA-256) form one group,
* the two rules are merged transitively (union-find), so a duplicate of a sample's photo joins that sample.
"""
from __future__ import annotations

import random

from backend.config import Settings
from backend.database import images as image_repo
from backend.errors import ValidationFailed
from backend.services import dataset_service, filesystem_dataset_service

SPLITS = ("train", "val", "test")


class _UnionFind:
    def __init__(self, items):
        self.parent = {i: i for i in items}

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def build_groups(images: list[dict]) -> list[list[int]]:
    uf = _UnionFind([i["id"] for i in images])
    first_by_sample: dict[str, int] = {}
    first_by_hash: dict[str, int] = {}
    for img in images:
        if img.get("sample_id"):
            uf.union(first_by_sample.setdefault(img["sample_id"], img["id"]), img["id"])
        uf.union(first_by_hash.setdefault(img["sha256"], img["id"]), img["id"])
    groups: dict[int, list[int]] = {}
    for img in images:
        groups.setdefault(uf.find(img["id"]), []).append(img["id"])
    return [sorted(ids) for _, ids in sorted(groups.items())]


def plan_split(groups: list[list[int]], ratios: dict[str, float], seed: int) -> dict[str, list[list[int]]]:
    """Assign whole groups to splits, aiming for the requested image-count ratios."""
    active = [s for s in SPLITS if ratios.get(s, 0) > 0]
    total = sum(len(g) for g in groups)
    targets = {s: ratios[s] * total for s in active}
    counts = {s: 0 for s in active}
    plan: dict[str, list[list[int]]] = {s: [] for s in SPLITS}

    ordered = list(groups)
    random.Random(seed).shuffle(ordered)
    ordered.sort(key=len, reverse=True)  # stable: big groups first, shuffled within equal sizes
    for group in ordered:
        best = max(active, key=lambda s: (targets[s] - counts[s], -active.index(s)))
        plan[best].append(group)
        counts[best] += len(group)
    return plan


def preview_split(
    conn,
    dataset_id: int,
    train: float = 0.7,
    val: float = 0.2,
    test: float = 0.1,
    seed: int = 42,
    settings: Settings | None = None,
) -> dict:
    dataset = dataset_service.get_dataset(conn, dataset_id, settings)
    if dataset.get("source_type") == "filesystem" and dataset.get("source_path"):
        ds_dir = filesystem_dataset_service.resolve_dataset_path(dataset["source_path"], settings)
        scanned = filesystem_dataset_service.inspect_filesystem_dataset(ds_dir)
        total_images = scanned["total_images"]
        splits_map = scanned["splits"]
        actual_ratios = {
            s: round(splits_map[s] / total_images, 4) if total_images else 0.0
            for s in SPLITS
        }
        return {
            "dataset_id": dataset_id,
            "seed": seed,
            "ratios": actual_ratios,
            "total_images": total_images,
            "total_groups": total_images,
            "splits": {
                name: {
                    "images": splits_map.get(name, 0),
                    "groups": splits_map.get(name, 0),
                    "image_ids": [],
                }
                for name in SPLITS
            },
            "groups_spanning_multiple_splits": 0,
            "warnings": [],
        }

    ratios = {"train": train, "val": val, "test": test}
    if abs(sum(ratios.values()) - 1.0) > 1e-3:
        raise ValidationFailed("train, val and test ratios must add up to 1.0.", details=ratios)

    images = image_repo.for_dataset(conn, dataset_id)
    groups = build_groups(images)
    plan = plan_split(groups, ratios, seed) if groups else {s: [] for s in SPLITS}

    split_of = {}
    for name, split_groups in plan.items():
        for group in split_groups:
            for image_id in group:
                split_of[image_id] = name
    leaking = sum(1 for g in groups if len({split_of[i] for i in g}) > 1)

    warnings = []
    for name in SPLITS:
        if ratios[name] > 0 and not plan[name] and groups:
            warnings.append(f"The '{name}' split is empty: the dataset has too few independent samples ({len(groups)}).")
    unlabelled = sum(1 for i in images if i["label_status"] != "labelled")
    if unlabelled:
        warnings.append(f"{unlabelled} of {len(images)} images are not labelled yet; label them before training.")
    if images and not any(i.get("sample_id") for i in images):
        warnings.append(
            "No sample_id values are set, so only byte-identical duplicates are grouped. "
            "Set sample_id for photos of the same physical part to prevent leakage."
        )

    return {
        "dataset_id": dataset_id,
        "seed": seed,
        "ratios": ratios,
        "total_images": len(images),
        "total_groups": len(groups),
        "splits": {
            name: {
                "images": sum(len(g) for g in plan[name]),
                "groups": len(plan[name]),
                "image_ids": sorted(i for g in plan[name] for i in g),
            }
            for name in SPLITS
        },
        "groups_spanning_multiple_splits": leaking,
        "warnings": warnings,
    }
