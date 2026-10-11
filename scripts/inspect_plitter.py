"""Inspect pLitterStreet annotation files and report class distributions."""
import json
from collections import Counter
from pathlib import Path

def inspect(json_path: Path, label: str):
    with json_path.open(encoding="utf-8") as f:
        d = json.load(f)
    cats = sorted(d["categories"], key=lambda c: c["id"])
    id_to_name = {c["id"]: c["name"] for c in cats}
    counts = Counter()
    for ann in d["annotations"]:
        counts[id_to_name.get(ann["category_id"], "?")] += 1

    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    n_img = len(d["images"])
    n_ann = len(d["annotations"])
    print(f"  Images      : {n_img:,}")
    print(f"  Annotations : {n_ann:,}")
    print(f"\n  {'ID':<6} {'Name':<35} {'Supercategory'}")
    print(f"  {'-'*6} {'-'*35} {'-'*20}")
    for c in cats:
        cnt = counts.get(c["name"], 0)
        pct = 100 * cnt / max(n_ann, 1)
        sup = c.get("supercategory", "")
        print(f"  {c['id']:<6} {c['name']:<35} {sup}")
    print(f"\n  Annotation counts:")
    for name, cnt in counts.most_common():
        pct = 100 * cnt / max(n_ann, 1)
        print(f"    {name:<35} {cnt:>7,}  ({pct:5.1f}%)")

base = Path("data/raw/plitter/annotations")
inspect(base / "10_class_splits" / "annotations_train.json", "pLitterStreet — 10-CLASS (train split)")
inspect(base / "10_class_splits" / "annotations_val.json",   "pLitterStreet — 10-CLASS (val split)")
inspect(base / "4_class_splits"  / "annotations_train.json", "pLitterStreet — 4-CLASS  (train split)")
