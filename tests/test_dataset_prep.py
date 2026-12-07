from pathlib import Path
import yaml

from src.dataset_prep import (
    CANONICAL_CLASSES,
    build_coco_to_canonical_map,
    build_pilot_coco_subset,
    convert_coco_to_yolo,
    filter_clean_coco_subset,
    generate_data_yaml,
    load_class_map,
    merge_yolo_dataset,
    select_pilot_images,
    split_coco_dataset,
)


def _sample_coco():
    return {
        "images": [
            {"id": 1, "file_name": "a.jpg", "width": 100, "height": 100},
            {"id": 2, "file_name": "b.jpg", "width": 100, "height": 100},
            {"id": 3, "file_name": "c.jpg", "width": 100, "height": 100},
            {"id": 4, "file_name": "d.jpg", "width": 100, "height": 100},
        ],
        "annotations": [
            {"id": 101, "image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10]},
            {"id": 102, "image_id": 1, "category_id": 2, "bbox": [20, 0, 10, 10]},
            {"id": 103, "image_id": 2, "category_id": 3, "bbox": [0, 0, 10, 10]},
            {"id": 104, "image_id": 3, "category_id": 4, "bbox": [0, 0, 10, 10]},
        ],
        "categories": [
            {"id": 1, "name": "litter"},
            {"id": 2, "name": "plastic bag"},
            {"id": 3, "name": "bottle"},
            {"id": 4, "name": "cup"},
        ],
    }


def test_select_pilot_images_prefers_annotated_and_high_value_images():
    coco = _sample_coco()
    ids = select_pilot_images(coco, n=2, seed=7)

    assert len(ids) == 2
    assert set(ids).issubset({1, 2, 3, 4})
    assert 1 in ids
    assert 2 in ids


def test_build_pilot_coco_subset_keeps_only_selected_images():
    coco = _sample_coco()
    subset = build_pilot_coco_subset(coco, image_ids=[1, 2])

    assert [img["id"] for img in subset["images"]] == [1, 2]
    assert {ann["id"] for ann in subset["annotations"]} == {101, 102, 103}


def test_convert_coco_to_yolo_and_generate_data_yaml(tmp_path):
    coco = {
        "images": [
            {"id": 1, "file_name": "a.jpg", "width": 100, "height": 100},
            {"id": 2, "file_name": "b.jpg", "width": 100, "height": 100},
        ],
        "annotations": [
            {"id": 11, "image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20]},
            {"id": 12, "image_id": 2, "category_id": 2, "bbox": [20, 20, 30, 30]},
        ],
        "categories": [
            {"id": 1, "name": "litter"},
            {"id": 2, "name": "plastic bag"},
        ],
    }
    src_dir = tmp_path / "src_images"
    src_dir.mkdir()
    for name in ["a.jpg", "b.jpg"]:
        (src_dir / name).write_bytes(b"placeholder")

    output_dir = tmp_path / "yolo_dataset"
    stats = convert_coco_to_yolo(
        coco,
        image_source_dir=src_dir,
        output_dir=output_dir,
        category_id_to_canonical={1: 0, 2: 4},
        split="train",
    )
    yaml_path = generate_data_yaml(
        output_dir,
        train_path="images/train",
        val_path="images/val",
        class_names=["litter", "plastic_bag"],
    )

    assert stats["images_processed"] == 2
    assert stats["annotations_converted"] == 2
    assert (output_dir / "images" / "train" / "a.jpg").exists()
    assert (output_dir / "labels" / "train" / "a.txt").exists()
    assert yaml_path.exists()
    loaded = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    assert loaded["nc"] == 2
    assert loaded["names"] == ["litter", "plastic_bag"]


def test_build_coco_to_canonical_map_for_keremberke_and_plitter():
    cfg_path = Path(__file__).resolve().parents[1] / "config" / "dataset_classes.yaml"
    class_map_cfg = load_class_map(cfg_path)

    kb_coco = {
        "categories": [
            {"id": 0, "name": "biodegradable"},
            {"id": 1, "name": "cardboard"},
            {"id": 2, "name": "glass"},
            {"id": 3, "name": "metal"},
            {"id": 4, "name": "paper"},
            {"id": 5, "name": "plastic"},
        ]
    }
    kb_map = build_coco_to_canonical_map(kb_coco, "keremberke_garbage", class_map_cfg)
    assert kb_map == {
        0: CANONICAL_CLASSES.index("biodegradable"),
        1: CANONICAL_CLASSES.index("cardboard"),
        2: CANONICAL_CLASSES.index("glass"),
        3: CANONICAL_CLASSES.index("metal"),
        4: CANONICAL_CLASSES.index("paper"),
        5: CANONICAL_CLASSES.index("plastic"),
    }

    pl_coco = {
        "categories": [
            {"id": 1, "name": "litter"},
            {"id": 2, "name": "pile"},
            {"id": 3, "name": "face mask"},
            {"id": 4, "name": "trash bin"},
            {"id": 5, "name": "plastic bag"},
            {"id": 6, "name": "bottle"},
        ]
    }
    pl_map = build_coco_to_canonical_map(pl_coco, "plitterstreet", class_map_cfg)
    assert pl_map[2] == CANONICAL_CLASSES.index("pile")
    assert pl_map[4] == CANONICAL_CLASSES.index("trash_bin")
    assert pl_map[5] == CANONICAL_CLASSES.index("plastic")
    assert pl_map[6] == CANONICAL_CLASSES.index("plastic")


def test_convert_coco_to_yolo_prefix_prevents_filename_collisions(tmp_path):
    src1 = tmp_path / "src1"
    src2 = tmp_path / "src2"
    src1.mkdir()
    src2.mkdir()
    (src1 / "001.jpg").write_bytes(b"from_kb")
    (src2 / "001.jpg").write_bytes(b"from_pl")

    coco1 = {
        "images": [{"id": 1, "file_name": "001.jpg", "width": 100, "height": 100}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20]}],
    }
    coco2 = {
        "images": [{"id": 1, "file_name": "001.jpg", "width": 100, "height": 100}],
        "annotations": [{"id": 1, "image_id": 1, "category_id": 2, "bbox": [30, 30, 20, 20]}],
    }

    out = tmp_path / "merged"
    convert_coco_to_yolo(coco1, src1, out, {1: 0}, split="train", filename_prefix="kb_")
    convert_coco_to_yolo(coco2, src2, out, {2: 6}, split="train", filename_prefix="pl_")

    assert (out / "images" / "train" / "kb_001.jpg").read_bytes() == b"from_kb"
    assert (out / "images" / "train" / "pl_001.jpg").read_bytes() == b"from_pl"
    assert (out / "labels" / "train" / "kb_001.txt").read_text().startswith("0 ")
    assert (out / "labels" / "train" / "pl_001.txt").read_text().startswith("6 ")


def test_filter_clean_coco_subset_excludes_generic_litter():
    coco = {
        "images": [
            {"id": 1, "file_name": "has_litter.jpg", "width": 100, "height": 100},
            {"id": 2, "file_name": "clean_bag_pile.jpg", "width": 100, "height": 100},
            {"id": 3, "file_name": "only_litter.jpg", "width": 100, "height": 100},
        ],
        "annotations": [
            {"id": 1, "image_id": 1, "category_id": 1, "bbox": [0, 0, 10, 10]},
            {"id": 2, "image_id": 1, "category_id": 2, "bbox": [10, 0, 10, 10]},
            {"id": 3, "image_id": 2, "category_id": 2, "bbox": [0, 0, 10, 10]},
            {"id": 4, "image_id": 2, "category_id": 3, "bbox": [20, 0, 10, 10]},
            {"id": 5, "image_id": 3, "category_id": 1, "bbox": [0, 0, 10, 10]},
        ],
        "categories": [
            {"id": 1, "name": "litter"},
            {"id": 2, "name": "plastic bag"},
            {"id": 3, "name": "pile"},
        ],
    }

    clean = filter_clean_coco_subset(
        coco,
        include_classes={"plastic bag", "pile"},
        exclude_classes={"litter"},
    )
    assert [img["id"] for img in clean["images"]] == [2]
    assert {ann["id"] for ann in clean["annotations"]} == {3, 4}


def test_split_coco_and_merge_yolo_roboflow_synonyms(tmp_path):
    cfg_path = Path(__file__).resolve().parents[1] / "config" / "dataset_classes.yaml"
    class_map_cfg = load_class_map(cfg_path)

    # Verify TACO mapping has valid canonical IDs and handles crisp packets & food waste
    taco_coco = {
        "categories": [
            {"id": 1, "name": "Crisp packet"},
            {"id": 2, "name": "Food waste"},
            {"id": 3, "name": "Styrofoam piece"},
            {"id": 4, "name": "Drink can"},
        ]
    }
    taco_map = build_coco_to_canonical_map(taco_coco, "taco", class_map_cfg)
    assert taco_map[1] == CANONICAL_CLASSES.index("plastic")
    assert taco_map[2] == CANONICAL_CLASSES.index("biodegradable")
    assert taco_map[3] == CANONICAL_CLASSES.index("plastic")
    assert taco_map[4] == CANONICAL_CLASSES.index("metal")

    # Verify split_coco_dataset
    full_coco = {
        "images": [{"id": i, "file_name": f"{i}.jpg", "width": 100, "height": 100} for i in range(10)],
        "annotations": [],
        "categories": [],
    }
    splits = split_coco_dataset(full_coco, train_ratio=0.8, val_ratio=0.1, seed=1)
    assert len(splits["train"]["images"]) == 8
    assert len(splits["val"]["images"]) == 1
    assert len(splits["test"]["images"]) == 1

    # Verify Roboflow YOLO export remapping (valid -> val, Trash Bag -> plastic, Garbage -> pile)
    rf_dir = tmp_path / "roboflow_export"
    (rf_dir / "valid" / "images").mkdir(parents=True)
    (rf_dir / "valid" / "labels").mkdir(parents=True)
    (rf_dir / "data.yaml").write_text("names: ['Trash Bag', 'Garbage Pile']\nnc: 2\n", encoding="utf-8")
    (rf_dir / "valid" / "images" / "sample.jpg").write_bytes(b"img")
    (rf_dir / "valid" / "labels" / "sample.txt").write_text("0 0.5 0.5 0.2 0.2\n1 0.3 0.3 0.4 0.4\n", encoding="utf-8")

    out_dir = tmp_path / "merged"
    counts = merge_yolo_dataset(rf_dir, out_dir, class_map_cfg["roboflow_synonyms"], prefix="rf_")
    assert counts == {"val": 1}
    lbl_lines = (out_dir / "labels" / "val" / "rf_sample.txt").read_text(encoding="utf-8").splitlines()
    assert lbl_lines[0].startswith(f"{CANONICAL_CLASSES.index('plastic')} ")
    assert lbl_lines[1].startswith(f"{CANONICAL_CLASSES.index('pile')} ")
