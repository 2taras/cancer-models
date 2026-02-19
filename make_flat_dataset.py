from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def numeric_sort_key(value: str):
    return (0, int(value)) if value.isdigit() else (1, value)


def find_single_image_by_id(photos_dir: Path, sample_id: str) -> Path | None:
    matches = [p for p in photos_dir.glob(f"{sample_id}.*") if p.is_file()]
    if not matches:
        return None
    if len(matches) > 1:
        raise ValueError(f"Multiple photo files for id '{sample_id}': {[m.name for m in matches]}")
    return matches[0]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Create a flat dataset package with one photos folder and two CSV files: "
            "labels.csv (id,yolo_label) and targets.csv (id,target_category)."
        )
    )
    parser.add_argument("--input", default=".", help="Input dataset root (default: current directory)")
    parser.add_argument("--output", default="flat_dataset", help="Output folder to create (default: flat_dataset)")
    parser.add_argument(
        "--classes",
        nargs="+",
        default=["cancer", "no_cancer", "other_illness"],
        help="Class folders to scan (default: cancer no_cancer other_illness)",
    )
    parser.add_argument("--labels-dir", default="labels", help="Labels folder name (default: labels)")
    parser.add_argument("--dry-run", action="store_true", help="Validate and print summary without writing files")
    args = parser.parse_args()

    input_root = Path(args.input).resolve()
    output_root = Path(args.output).resolve()

    labels_dir = input_root / args.labels_dir
    class_dirs = [input_root / class_name for class_name in args.classes]

    missing_dirs = [str(p) for p in [labels_dir, *class_dirs] if not p.exists()]
    if missing_dirs:
        raise SystemExit(f"Missing required folders: {missing_dirs}")

    samples: dict[str, dict[str, str | Path | None]] = {}

    for class_dir in class_dirs:
        category = class_dir.name
        for image_path in class_dir.iterdir():
            if not image_path.is_file() or image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            sample_id = image_path.stem
            if sample_id in samples:
                prev = samples[sample_id]["image_path"]
                raise SystemExit(
                    f"Duplicate sample id '{sample_id}' across class folders: {prev} and {image_path}"
                )

            label_path = labels_dir / f"{sample_id}.txt"
            yolo_label = label_path.read_text(encoding="utf-8") if label_path.exists() else ""

            samples[sample_id] = {
                "id": sample_id,
                "category": category,
                "image_path": image_path,
                "image_name": image_path.name,
                "yolo_label": yolo_label,
            }

    if not samples:
        raise SystemExit("No images found in class folders.")

    sorted_ids = sorted(samples.keys(), key=numeric_sort_key)

    photos_dir = output_root / "photos"
    labels_csv = output_root / "labels.csv"
    targets_csv = output_root / "targets.csv"

    print(f"Input root: {input_root}")
    print(f"Output root: {output_root}")
    print(f"Total samples: {len(sorted_ids)}")

    unlabeled_count = sum(1 for sample_id in sorted_ids if not str(samples[sample_id]["yolo_label"]).strip())
    print(f"Unlabeled samples: {unlabeled_count}")

    if args.dry_run:
        print("Dry run complete. No files written.")
        return

    output_root.mkdir(parents=True, exist_ok=True)
    photos_dir.mkdir(parents=True, exist_ok=True)

    with labels_csv.open("w", newline="", encoding="utf-8") as f_labels:
        writer = csv.writer(f_labels)
        writer.writerow(["id", "yolo_label"])
        for sample_id in sorted_ids:
            writer.writerow([sample_id, samples[sample_id]["yolo_label"]])

    with targets_csv.open("w", newline="", encoding="utf-8") as f_targets:
        writer = csv.writer(f_targets)
        writer.writerow(["id", "target_category"])
        for sample_id in sorted_ids:
            writer.writerow([sample_id, samples[sample_id]["category"]])

    copied = 0
    for sample_id in sorted_ids:
        source_path = Path(str(samples[sample_id]["image_path"]))
        destination_path = photos_dir / source_path.name
        shutil.copy2(source_path, destination_path)
        copied += 1

    print(f"Wrote: {labels_csv}")
    print(f"Wrote: {targets_csv}")
    print(f"Copied photos: {copied} -> {photos_dir}")


if __name__ == "__main__":
    main()
