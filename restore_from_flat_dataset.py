from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path


def numeric_sort_key(value: str):
    return (0, int(value)) if value.isdigit() else (1, value)


def find_single_photo_by_id(photos_dir: Path, sample_id: str) -> Path | None:
    matches = [p for p in photos_dir.glob(f"{sample_id}.*") if p.is_file()]
    if not matches:
        return None
    if len(matches) > 1:
        raise ValueError(f"Multiple photos for id '{sample_id}': {[m.name for m in matches]}")
    return matches[0]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Restore class-folder dataset from flat package: photos/, labels.csv, targets.csv. "
            "Recreates class directories and labels directory."
        )
    )
    parser.add_argument("--input", default="flat_dataset", help="Flat package folder (default: flat_dataset)")
    parser.add_argument("--output", default="restored_dataset", help="Restored dataset folder (default: restored_dataset)")
    parser.add_argument("--photos-dir", default="photos", help="Photos folder name inside input (default: photos)")
    parser.add_argument("--labels-csv", default="labels.csv", help="Labels CSV file name (default: labels.csv)")
    parser.add_argument("--targets-csv", default="targets.csv", help="Targets CSV file name (default: targets.csv)")
    parser.add_argument("--dry-run", action="store_true", help="Validate and print summary without writing files")
    args = parser.parse_args()

    input_root = Path(args.input).resolve()
    output_root = Path(args.output).resolve()

    photos_dir = input_root / args.photos_dir
    labels_csv_path = input_root / args.labels_csv
    targets_csv_path = input_root / args.targets_csv

    for required in [photos_dir, labels_csv_path, targets_csv_path]:
        if not required.exists():
            raise SystemExit(f"Missing required input: {required}")

    targets: dict[str, str] = {}
    with targets_csv_path.open("r", newline="", encoding="utf-8") as f_targets:
        reader = csv.DictReader(f_targets)
        if reader.fieldnames is None:
            raise SystemExit("targets.csv is missing a header row")
        target_headers = set(reader.fieldnames)
        if {"id", "target_category"}.difference(target_headers):
            raise SystemExit("targets.csv must contain headers: id,target_category")
        for row in reader:
            sample_id = str(row["id"]).strip()
            category = str(row["target_category"]).strip()
            if not sample_id:
                continue
            if not category:
                raise SystemExit(f"Empty target_category for id '{sample_id}'")
            if sample_id in targets:
                raise SystemExit(f"Duplicate id in targets.csv: '{sample_id}'")
            targets[sample_id] = category

    labels: dict[str, str] = {}
    with labels_csv_path.open("r", newline="", encoding="utf-8") as f_labels:
        reader = csv.DictReader(f_labels)
        if reader.fieldnames is None:
            raise SystemExit("labels.csv is missing a header row")
        label_headers = set(reader.fieldnames)
        if {"id", "yolo_label"}.difference(label_headers):
            raise SystemExit("labels.csv must contain headers: id,yolo_label")
        for row in reader:
            sample_id = str(row["id"]).strip()
            if not sample_id:
                continue
            labels[sample_id] = str(row["yolo_label"])

    if not targets:
        raise SystemExit("No targets found in targets.csv")

    categories = sorted(set(targets.values()))
    sorted_ids = sorted(targets.keys(), key=numeric_sort_key)

    missing_photos: list[str] = []
    for sample_id in sorted_ids:
        photo = find_single_photo_by_id(photos_dir, sample_id)
        if photo is None:
            missing_photos.append(sample_id)

    if missing_photos:
        preview = ", ".join(missing_photos[:10])
        raise SystemExit(
            f"Missing photo file for {len(missing_photos)} ids (first: {preview}). "
            "Expected files like <id>.<ext> in photos/."
        )

    print(f"Input root: {input_root}")
    print(f"Output root: {output_root}")
    print(f"Samples to restore: {len(sorted_ids)}")
    print(f"Categories: {categories}")

    unlabeled = sum(1 for sample_id in sorted_ids if not labels.get(sample_id, "").strip())
    print(f"Unlabeled samples: {unlabeled}")

    if args.dry_run:
        print("Dry run complete. No files written.")
        return

    output_root.mkdir(parents=True, exist_ok=True)
    restored_labels_dir = output_root / "labels"
    restored_labels_dir.mkdir(parents=True, exist_ok=True)

    for category in categories:
        (output_root / category).mkdir(parents=True, exist_ok=True)

    copied = 0
    written_labels = 0

    for sample_id in sorted_ids:
        category = targets[sample_id]
        photo_path = find_single_photo_by_id(photos_dir, sample_id)
        if photo_path is None:
            continue

        destination_photo = output_root / category / photo_path.name
        shutil.copy2(photo_path, destination_photo)
        copied += 1

        label_text = labels.get(sample_id, "")
        if label_text.strip():
            (restored_labels_dir / f"{sample_id}.txt").write_text(label_text, encoding="utf-8")
            written_labels += 1

    print(f"Copied photos: {copied}")
    print(f"Written label files: {written_labels}")
    print(f"Restored labels dir: {restored_labels_dir}")


if __name__ == "__main__":
    main()
