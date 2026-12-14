"""DentalVision AI: tooth numbering (FDI) and abnormality detection on DENTEX panoramic radiographs.

Research prototype. Not for diagnosis or treatment.
DENTEX is CC BY-NC-SA 4.0: non-commercial use only.

Two detectors, because DENTEX labels them on different image subsets:
  fdi      32 tooth classes, trained on the quadrant + enumeration subset
  disease  4 abnormality classes, trained on the fully labelled subset
An abnormality gets an FDI number from the tooth box it overlaps most.
"""
import argparse
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

SEED = 42
SPLIT = {"train": 0.70, "val": 0.15, "test": 0.15}  # fixed before any training
FDI = [q * 10 + t for q in (1, 2, 3, 4) for t in range(1, 9)]
DISEASES = ["Impacted", "Caries", "Periapical Lesion", "Deep Caries"]
PRIMARY_METRIC = "map50"  # fixed before any training
HASH_DISTANCE = 4  # bits out of 256; images this close are kept in the same split

plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
                     "savefig.dpi": 300, "savefig.bbox": "tight"})


# ---------------------------------------------------------------- reading DENTEX
def find_annotations(root):
    """Return {task: json path}, told apart by their category keys, not by folder names."""
    found = {}
    for path in sorted(Path(root).rglob("*.json")):
        if "val" in path.name.lower():
            continue
        data = json.loads(path.read_text())
        if not isinstance(data, dict) or "annotations" not in data:
            continue
        if "categories_3" in data:
            found["disease"] = path
        elif "categories_2" in data:
            found["fdi"] = path
    return found


def class_of(task, data, ann):
    name = lambda k: next(c["name"] for c in data[f"categories_{k}"] if c["id"] == ann[f"category_id_{k}"])
    if task == "disease":
        return DISEASES.index(name(3))
    return FDI.index(int(name(1)) * 10 + int(name(2)))


def load_records(json_path, task):
    """One record per image: path, size and [(class, x, y, w, h)] in pixels."""
    json_path = Path(json_path)
    data = json.loads(json_path.read_text())
    files = {p.name: p for p in json_path.parent.rglob("*")
             if p.suffix.lower() in {".png", ".jpg", ".jpeg"}}
    boxes, skipped = defaultdict(list), 0
    for ann in data["annotations"]:
        try:
            x, y, w, h = ann["bbox"]
            if w <= 0 or h <= 0:
                raise ValueError("empty box")
            boxes[ann["image_id"]].append((class_of(task, data, ann), x, y, w, h))
        except (KeyError, StopIteration, ValueError):
            skipped += 1
    records, missing = [], 0
    for image in data["images"]:
        path = files.get(image["file_name"])
        if path is None:
            missing += 1
        elif boxes[image["id"]]:
            records.append({"path": str(path), "name": image["file_name"], "width": image["width"],
                            "height": image["height"], "boxes": boxes[image["id"]]})
    print(f"{task}: {len(records)} images, {sum(len(r['boxes']) for r in records)} boxes, "
          f"{skipped} bad annotations skipped, {missing} images not found")
    return records


# ---------------------------------------------------------------- duplicates and split
def dhash(path):
    a = np.asarray(Image.open(path).convert("L").resize((17, 16)), dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).flatten()


def group_near_duplicates(records):
    """DENTEX has no patient IDs, so look-alike images are grouped and never split apart."""
    hashes = np.array([dhash(r["path"]) for r in records])
    parent = list(range(len(records)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(records)):
        for j in np.nonzero((hashes[i + 1:] != hashes[i]).sum(1) <= HASH_DISTANCE)[0]:
            parent[root(i + 1 + int(j))] = root(i)
    return [root(i) for i in range(len(records))]


def split_records(records, seed=SEED):
    groups = defaultdict(list)
    for record, g in zip(records, group_near_duplicates(records)):
        groups[g].append(record)
    order = sorted(groups.values(), key=lambda rs: min(r["name"] for r in rs))
    random.Random(seed).shuffle(order)
    total, out, done = len(records), {k: [] for k in SPLIT}, 0
    for group in order:
        frac = (done + len(group) / 2) / total
        key = "train" if frac < SPLIT["train"] else "val" if frac < SPLIT["train"] + SPLIT["val"] else "test"
        out[key] += group
        done += len(group)
    return out


def write_yolo(splits, names, out):
    out = Path(out)
    for split, records in splits.items():
        for sub in ("images", "labels"):
            (out / sub / split).mkdir(parents=True, exist_ok=True)
        for r in records:
            stem = Path(r["name"]).stem
            shutil.copy(r["path"], out / "images" / split / r["name"])
            lines = []
            for c, x, y, w, h in r["boxes"]:
                x0, y0 = max(x, 0), max(y, 0)
                x1, y1 = min(x + w, r["width"]), min(y + h, r["height"])
                lines.append(f"{c} {(x0 + x1) / 2 / r['width']:.6f} {(y0 + y1) / 2 / r['height']:.6f} "
                             f"{(x1 - x0) / r['width']:.6f} {(y1 - y0) / r['height']:.6f}")
            (out / "labels" / split / f"{stem}.txt").write_text("\n".join(lines))
    cfg = out / "data.yaml"
    cfg.write_text(f"path: {out.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
                   f"names: {json.dumps([str(n) for n in names])}\n")
    return cfg


# ---------------------------------------------------------------- scoring
def iou(a, b):
    """IoU between two arrays of x0, y0, x1, y1 boxes."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(rb - lt, 0, None).prod(2)
    area = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / np.maximum(area(a)[:, None] + area(b)[None] - inter, 1e-9)


def match(truth, preds, threshold=0.5):
    """Greedy same-class matching. Returns [(class, confidence, is_true_positive)]."""
    used, rows = set(), []
    for cls, conf, box in sorted(preds, key=lambda p: -p[1]):
        best, best_iou = None, threshold
        for i, (t_cls, t_box) in enumerate(truth):
            if t_cls == cls and i not in used:
                v = iou(box, t_box)[0, 0]
                if v >= best_iou:
                    best, best_iou = i, v
        if best is not None:
            used.add(best)
        rows.append((cls, conf, best is not None))
    return rows


def average_precision(confs, hits, n_truth):
    if n_truth == 0:
        return np.nan
    if len(confs) == 0:
        return 0.0
    hits = np.asarray(hits, float)[np.argsort(-np.asarray(confs), kind="stable")]
    recall = np.cumsum(hits) / n_truth
    precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum(np.diff(np.concatenate([[0], recall])) * precision))


def map50(per_image, n_classes, index=None):
    """per_image: list of (truth, matches). Mean AP at IoU 0.5 over classes present."""
    confs, hits, n = defaultdict(list), defaultdict(list), Counter()
    for i in (range(len(per_image)) if index is None else index):
        truth, matches = per_image[i]
        n.update(c for c, _ in truth)
        for c, conf, hit in matches:
            confs[c].append(conf)
            hits[c].append(hit)
    ap = {c: average_precision(confs[c], hits[c], n[c]) for c in range(n_classes) if n[c]}
    return float(np.mean(list(ap.values()))) if ap else np.nan, ap


def bootstrap(per_image, n_classes, n_boot=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    values = [map50(per_image, n_classes, rng.integers(0, len(per_image), len(per_image)))[0]
              for _ in range(n_boot)]
    return np.nanpercentile(values, [2.5, 97.5])


# ---------------------------------------------------------------- figures
def save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def draw_boxes(ax, path, truth=(), preds=(), names=()):
    ax.imshow(Image.open(path).convert("L"), cmap="gray")
    for boxes, colour, style in ((truth, "#f0b000", "-"), (preds, "#2a9df4", "--")):
        for item in boxes:
            cls, box = item[0], item[-1]
            x0, y0, x1, y1 = box
            ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=colour, ls=style, lw=1))
            ax.text(x0, y0 - 4, str(names[cls]), color=colour, fontsize=6)
    ax.axis("off")


def truth_of(record):
    return [(c, (x, y, x + w, y + h)) for c, x, y, w, h in record["boxes"]]


def eda(splits, names, out, title):
    """Development images only (train and validation). The test images are not looked at."""
    dev = splits["train"] + splits["val"]
    counts = {s: Counter(c for r in splits[s] for c, *_ in r["boxes"]) for s in ("train", "val")}
    fig, ax = plt.subplots(figsize=(max(6, len(names) * 0.28), 3.5))
    x = np.arange(len(names))
    ax.bar(x - 0.2, [counts["train"][i] for i in x], 0.4, label="train", color="#2a78d6")
    ax.bar(x + 0.2, [counts["val"][i] for i in x], 0.4, label="validation", color="#e07b39", hatch="//")
    ax.set_xticks(x, [str(n) for n in names], rotation=90 if len(names) > 8 else 0)
    ax.set_ylabel("Boxes")
    ax.set_title(f"{title}: boxes per class")
    ax.legend(frameon=False)
    save(fig, Path(out) / "eda_class_counts.png")

    fig, axes = plt.subplots(1, 3, figsize=(10, 3))
    w = [b[3] / r["width"] for r in dev for b in r["boxes"]]
    h = [b[4] / r["height"] for r in dev for b in r["boxes"]]
    axes[0].scatter(w, h, s=4, alpha=0.3, color="#2a78d6")
    axes[0].set(xlabel="Box width (share of image)", ylabel="Box height (share of image)")
    axes[1].hist([len(r["boxes"]) for r in dev], bins=20, color="#2a78d6")
    axes[1].set(xlabel="Boxes per image", ylabel="Images")
    axes[2].scatter([r["width"] for r in dev], [r["height"] for r in dev], s=6, alpha=0.4, color="#2a78d6")
    axes[2].set(xlabel="Image width (px)", ylabel="Image height (px)")
    fig.tight_layout()
    save(fig, Path(out) / "eda_sizes.png")

    picks = random.Random(SEED).sample(splits["train"], min(4, len(splits["train"])))
    fig, axes = plt.subplots(2, 2, figsize=(10, 5.5))
    for ax in axes.flat:
        ax.axis("off")
    for ax, r in zip(axes.flat, picks):
        draw_boxes(ax, r["path"], truth_of(r), names=names)
    fig.tight_layout()
    save(fig, Path(out) / "eda_samples.png")


def evaluation_figures(records, predictions, names, out, conf=0.25):
    per_image = [(truth_of(r), match(truth_of(r), p)) for r, p in zip(records, predictions)]
    score, ap = map50(per_image, len(names))
    out = Path(out)

    fig, ax = plt.subplots(figsize=(5, 4))
    styles = ["-", "--", "-.", ":"]
    n_truth = Counter(c for t, _ in per_image for c, _ in t)
    shown = sorted(ap, key=lambda c: -n_truth[c])[:4] if len(names) <= 4 else []
    groups = [(str(names[c]), {c}) for c in shown] or [("all classes pooled", set(ap))]
    for i, (label, classes) in enumerate(groups):
        rows = sorted((m for _, ms in per_image for m in ms if m[0] in classes), key=lambda m: -m[1])
        hits = np.array([m[2] for m in rows], float)
        total = sum(n_truth[c] for c in classes)
        if len(hits) and total:
            ax.plot(np.cumsum(hits) / total, np.cumsum(hits) / np.arange(1, len(hits) + 1),
                    ls=styles[i % 4], label=label)
    ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02))
    if ax.lines:
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=2)
    save(fig, out / "precision_recall.png")

    fig, ax = plt.subplots(figsize=(max(5, len(names) * 0.25), 3.5))
    keys = sorted(ap)
    ax.bar(range(len(keys)), [ap[c] for c in keys], color="#2a78d6")
    ax.set_xticks(range(len(keys)), [str(names[c]) for c in keys], rotation=90 if len(keys) > 8 else 0)
    ax.set(ylabel="Average precision (IoU 0.5)", ylim=(0, 1))
    save(fig, out / "ap_per_class.png")

    # confusion matrix: match on overlap alone, so wrong-class boxes show up
    n = len(names)
    cm = np.zeros((n + 1, n + 1), int)
    errors = []
    for r, preds in zip(records, predictions):
        truth, kept, used = truth_of(r), [p for p in preds if p[1] >= conf], set()
        wrong = 0
        for cls, _, box in sorted(kept, key=lambda p: -p[1]):
            overlaps = [(iou(box, b)[0, 0], i, c) for i, (c, b) in enumerate(truth) if i not in used]
            best = max(overlaps, default=(0, None, None))
            if best[0] >= 0.5:
                used.add(best[1])
                cm[best[2], cls] += 1
                wrong += best[2] != cls
            else:
                cm[n, cls] += 1
                wrong += 1
        for i, (c, _) in enumerate(truth):
            if i not in used:
                cm[c, n] += 1
                wrong += 1
        errors.append(wrong / max(len(truth) + len(kept), 1))
    share = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    labels = [str(x) for x in names] + ["none"]
    size = max(5, len(labels) * 0.22)
    fig, ax = plt.subplots(figsize=(size, size))
    im = ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    small = 5 if n > 8 else 9
    ax.set_xticks(range(n + 1), labels, rotation=90, fontsize=small)
    ax.set_yticks(range(n + 1), labels, fontsize=small)
    ax.set(xlabel="Predicted", ylabel="Truth")
    if n <= 8:
        for i in range(n + 1):
            for j in range(n + 1):
                ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if share[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, shrink=0.7, label="Share of row")
    save(fig, out / "confusion_matrix.png")

    fig, axes = plt.subplots(3, 2, figsize=(10, 8))
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, np.argsort(errors)[::-1][:6]):
        draw_boxes(ax, records[i]["path"], truth_of(records[i]),
                   [p for p in predictions[i] if p[1] >= conf], names)
    fig.suptitle("Worst images (solid amber: truth; dashed blue: model)")
    fig.tight_layout()
    save(fig, out / "worst_cases.png")
    return per_image, score, ap


# ---------------------------------------------------------------- training
def predict(model, records, imgsz):
    out = []
    for r in records:
        res = model.predict(r["path"], imgsz=imgsz, conf=0.001, verbose=False)[0]
        out.append([(int(c), float(s), tuple(map(float, b))) for c, s, b in
                    zip(res.boxes.cls.tolist(), res.boxes.conf.tolist(), res.boxes.xyxy.tolist())])
    return out


def assign_fdi(findings, teeth, min_overlap=0.1):
    """Give each abnormality the FDI number of the tooth box it overlaps most."""
    out = []
    for cls, conf, box in findings:
        overlaps = [(iou(box, b)[0, 0], c) for c, _, b in teeth]
        best = max(overlaps, default=(0, None))
        out.append((DISEASES[cls], FDI[best[1]] if best[0] >= min_overlap else None, round(conf, 3)))
    return out


def run_task(task, json_path, work, results, candidates, epochs, imgsz, batch):
    from ultralytics import YOLO

    names = DISEASES if task == "disease" else FDI
    splits = split_records(load_records(json_path, task))
    data_yaml = write_yolo(splits, names, Path(work) / task)
    figures = Path(results) / "figures" / task
    eda(splits, names, figures, task)
    (Path(results) / f"{task}_split.json").write_text(
        json.dumps({k: sorted(r["name"] for r in v) for k, v in splits.items()}))

    summary = {"split": {k: len(v) for k, v in splits.items()}, "validation": {}}
    weights = {}
    for name in candidates:  # the first is the baseline
        model = YOLO(f"{name}.pt")
        model.train(data=str(data_yaml), epochs=epochs, imgsz=imgsz, batch=batch, seed=SEED,
                    deterministic=True, patience=25, project=str(Path(work) / "runs" / task), name=name,
                    exist_ok=True, plots=False, verbose=False,
                    fliplr=0.0,  # a mirrored radiograph would swap left and right tooth numbers
                    flipud=0.0, hsv_h=0.0, hsv_s=0.0, degrees=5.0)
        weights[name] = str(model.trainer.best)
        preds = predict(YOLO(weights[name]), splits["val"], imgsz)
        _, score, _ = evaluation_figures(splits["val"], preds, names, figures / f"validation_{name}")
        summary["validation"][name] = score

    chosen = max(summary["validation"], key=lambda k: np.nan_to_num(summary["validation"][k], nan=-1))
    summary["chosen"] = chosen
    marker = Path(results) / f"{task}_test_used.json"
    if marker.exists():
        raise SystemExit(f"The {task} test images were already used. Report that run.")
    best = YOLO(weights[chosen])
    for name in dict.fromkeys([candidates[0], chosen]):
        preds = predict(YOLO(weights[name]), splits["test"], imgsz)
        out = figures / f"test_{name}"
        per_image, score, ap = evaluation_figures(splits["test"], preds, names, out)
        low, high = bootstrap(per_image, len(names))
        summary.setdefault("test", {})[name] = {
            PRIMARY_METRIC: score, "ci95": [float(low), float(high)],
            "ap_per_class": {str(names[c]): v for c, v in ap.items()}}
    marker.write_text(json.dumps(summary, indent=2))

    fig, ax = plt.subplots(figsize=(5, 3.2))
    labels = list(summary["test"])
    values = [summary["test"][k][PRIMARY_METRIC] for k in labels]
    err = [[max(v - summary["test"][k]["ci95"][0], 0) for k, v in zip(labels, values)],
           [max(summary["test"][k]["ci95"][1] - v, 0) for k, v in zip(labels, values)]]
    ax.bar(labels, values, yerr=err, capsize=4, color="#2a78d6")
    ax.set(ylabel="Test mAP at IoU 0.5 (95% CI)", ylim=(0, 1))
    save(fig, figures / "test_comparison.png")
    return summary, best


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="folder holding the extracted DENTEX training data")
    p.add_argument("--work", default="work", help="scratch folder: images, labels, weights")
    p.add_argument("--results", default="results", help="figures and scores to bring back")
    p.add_argument("--models", nargs="+", default=["yolo11n", "yolo11s"])
    p.add_argument("--tasks", nargs="+", default=["fdi", "disease"])
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=1280)
    p.add_argument("--batch", type=int, default=8)
    a = p.parse_args(argv)
    found = find_annotations(a.data)
    print("annotation files:", {k: str(v) for k, v in found.items()})
    missing = [t for t in a.tasks if t not in found]
    if missing:
        raise SystemExit(f"no annotation file found for: {missing}")
    Path(a.results).mkdir(parents=True, exist_ok=True)
    everything = {}
    for task in a.tasks:
        everything[task], _ = run_task(task, found[task], a.work, a.results, a.models, a.epochs, a.imgsz, a.batch)
    (Path(a.results) / "summary.json").write_text(json.dumps(everything, indent=2))
    print(json.dumps(everything, indent=2))


if __name__ == "__main__":
    main()
