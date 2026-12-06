"""Dataset, model, and inspection statistics service."""
from __future__ import annotations

from collections import Counter

from backend.config import Settings
from backend.database import datasets as dataset_repo
from backend.database import products as product_repo
from backend.database import stats as repo
from backend.errors import NotFoundError
from backend.services import evaluation_service
from backend.services import filesystem_dataset_service as fs_service


def _merge_dimensions(base_dim: dict, base_count: int, fs_summaries: list[dict]) -> dict:
    total_n = base_count + sum(s["total_images"] for s in fs_summaries)
    if total_n == 0:
        return base_dim

    res_counter: Counter[tuple[int, int]] = Counter()
    for r in base_dim.get("common_resolutions") or []:
        res_counter[(r["width"], r["height"])] += r["count"]
    for s in fs_summaries:
        for r in s["dimensions"].get("common_resolutions") or []:
            res_counter[(r["width"], r["height"])] += r["count"]

    min_w = base_dim["min_width"]
    max_w = base_dim["max_width"]
    min_h = base_dim["min_height"]
    max_h = base_dim["max_height"]
    weighted_w = (base_dim["avg_width"] or 0.0) * base_count
    weighted_h = (base_dim["avg_height"] or 0.0) * base_count
    dim_total = base_count

    for s in fs_summaries:
        d = s["dimensions"]
        n = s["total_images"]
        if not n or d["min_width"] is None:
            continue
        min_w = d["min_width"] if min_w is None else min(min_w, d["min_width"])
        max_w = d["max_width"] if max_w is None else max(max_w, d["max_width"])
        min_h = d["min_height"] if min_h is None else min(min_h, d["min_height"])
        max_h = d["max_height"] if max_h is None else max(max_h, d["max_height"])
        weighted_w += (d["avg_width"] or 0.0) * n
        weighted_h += (d["avg_height"] or 0.0) * n
        dim_total += n

    common_res = [
        {"width": w, "height": h, "count": cnt}
        for (w, h), cnt in sorted(res_counter.items(), key=lambda kv: (-kv[1], -kv[0][0]))[:10]
    ]
    return {
        "min_width": min_w,
        "max_width": max_w,
        "avg_width": round(weighted_w / dim_total, 1) if dim_total else None,
        "min_height": min_h,
        "max_height": max_h,
        "avg_height": round(weighted_h / dim_total, 1) if dim_total else None,
        "common_resolutions": common_res,
    }


def get_stats(
    conn,
    product_id: int | None = None,
    dataset_id: int | None = None,
    settings: Settings | None = None,
) -> dict:
    if product_id is not None and not product_repo.get(conn, product_id):
        raise NotFoundError(f"Product {product_id} was not found.")
    if dataset_id is not None:
        dataset = dataset_repo.get(conn, dataset_id)
        if not dataset:
            raise NotFoundError(f"Dataset {dataset_id} was not found.")
        if product_id is not None and dataset["product_id"] != product_id:
            raise NotFoundError(f"Dataset {dataset_id} does not belong to product {product_id}.")

    stats = repo.compute(conn, product_id, dataset_id)
    uploaded_n = stats["uploaded_images"]

    # Merge matching filesystem datasets within scope
    ds_rows = dataset_repo.list_all(conn, product_id)
    if dataset_id is not None:
        ds_rows = [d for d in ds_rows if d["id"] == dataset_id]

    fs_summaries: list[dict] = []
    fs_by_product: Counter[int] = Counter()
    fs_by_dataset: dict[int, int] = {}
    fs_images_total = 0
    fs_bytes_total = 0
    split_dist = dict(stats["split_distribution"])
    class_dist = dict(stats["class_distribution"])
    format_dist = dict(stats["format_distribution"])
    label_dist = dict(stats["label_status_distribution"])

    for d in ds_rows:
        if d.get("source_type") != "filesystem" or not d.get("source_path"):
            continue
        summary = fs_service.get_dataset_fs_summary(d, settings)
        if not summary or not summary["exists"]:
            continue
        fs_summaries.append(summary)
        cnt = int(summary["total_images"])
        fs_images_total += cnt
        fs_bytes_total += int(summary["total_size_bytes"])
        fs_by_product[d["product_id"]] += cnt
        fs_by_dataset[d["id"]] = cnt
        label_dist["labelled"] = label_dist.get("labelled", 0) + cnt
        for sp, sp_cnt in summary["splits"].items():
            split_dist[sp] = split_dist.get(sp, 0) + int(sp_cnt)
        for cls_name, cls_cnt in summary["class_counts"].items():
            class_dist[cls_name] = class_dist.get(cls_name, 0) + int(cls_cnt)
        for fmt, fmt_cnt in summary["format_distribution"].items():
            format_dist[fmt] = format_dist.get(fmt, 0) + int(fmt_cnt)

    for row in stats["images_per_product"]:
        row["image_count"] += fs_by_product.get(row["product_id"], 0)
    for row in stats["images_per_dataset"]:
        row["image_count"] += fs_by_dataset.get(row["dataset_id"], 0)

    stats["uploaded_images"] = uploaded_n
    stats["filesystem_images"] = fs_images_total
    stats["total_images"] = uploaded_n + fs_images_total
    stats["total_size_bytes"] += fs_bytes_total
    stats["format_distribution"] = dict(sorted(format_dist.items(), key=lambda kv: -kv[1]))
    stats["label_status_distribution"] = label_dist
    stats["split_distribution"] = split_dist
    stats["class_distribution"] = class_dist
    stats["dimensions"] = _merge_dimensions(stats["dimensions"], uploaded_n, fs_summaries)

    if product_id is None and dataset_id is None:
        stats.update(repo.entity_counts(conn))

    stats.update(repo.inspection_stats(conn, product_id=product_id))
    if settings is not None:
        stats["model_evaluations"] = evaluation_service.get_product_evaluation_summaries(
            conn, settings, product_id=product_id
        )
    else:
        stats["model_evaluations"] = []

    stats["scope"] = {"product_id": product_id, "dataset_id": dataset_id}
    return stats
