"""Поділ ЛР3, контроль вибірок та єдине перетворення зображень."""

import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np
import torch
from PIL import Image
from torchvision import transforms


CLASSES = ("buildings", "forest", "glacier", "mountain", "sea", "street")
EXPECTED_SPLIT = {"train": (1200, 11_993_084), "test": (1502, 33_351_444)}
EXPECTED_CAL_COUNTS = dict(zip(CLASSES, (40, 35, 36, 33, 29, 27)))
QUALITY_BATCH_SIZE = 64


@dataclass(frozen=True)
class Sample:
    filename: str
    class_name: str
    path: Path


def summarize(samples):
    counts = Counter(sample.class_name for sample in samples)
    return {
        "count": len(samples),
        "filename_sum": sum(int(Path(sample.filename).stem) for sample in samples),
        "classes": {name: counts[name] for name in CLASSES},
    }


def choose_column(headers, names):
    for name in names:
        if name in headers:
            return name
    raise ValueError(f"У split.csv очікується один зі стовпців {', '.join(names)}.")


def load_split(csv_path, dataset_root):
    """Залишає test у порядку CSV. Validation не читається з диска."""
    split = {"train": [], "test": []}
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        headers = reader.fieldnames or []
        part_key = choose_column(headers, ("part",))
        file_key = choose_column(
            headers, ("filename", "file_name", "file", "image", "path", "rel_path", "relative_path")
        )
        class_key = choose_column(headers, ("class", "class_name", "label", "category", "target"))
        for row in reader:
            part = (row[part_key] or "").strip()
            if part in ("val", "validation"):
                continue
            if part not in split:
                raise ValueError(f"Рядок {reader.line_num} у split.csv: невідома частина {part!r}.")
            class_name = (row[class_key] or "").strip()
            if class_name.isascii() and class_name.isdecimal() and int(class_name) < len(CLASSES):
                class_name = CLASSES[int(class_name)]
            filename = PurePosixPath((row[file_key] or "").strip().replace("\\", "/")).name
            stem = Path(filename).stem
            if class_name not in CLASSES or Path(filename).suffix.lower() != ".jpg" or not (
                stem.isascii() and stem.isdecimal()
            ):
                raise ValueError(f"Рядок {reader.line_num} у split.csv: некоректний клас або ім'я JPG.")
            folder = f"seg_{part}"
            split[part].append(Sample(filename, class_name, dataset_root / folder / folder / class_name / filename))

    control = {part: summarize(samples) for part, samples in split.items()}
    for part, expected in EXPECTED_SPLIT.items():
        observed = (control[part]["count"], control[part]["filename_sum"])
        if observed != expected:
            raise ValueError(f"Поділ {part}: отримано {observed}, очікується {expected}. Перевірте поділ ЛР3.")
    filenames = [sample.filename for samples in split.values() for sample in samples]
    if len(filenames) != len(set(filenames)):
        raise ValueError("У train і test знайдено повторювані імена зображень.")
    return split, control


def calibration_samples(train):
    ordered = sorted(train, key=lambda sample: sample.filename)
    indices = np.random.default_rng(0).permutation(1200)[:200]
    selected = [ordered[index] for index in indices]
    control = summarize(selected)
    if control != {"count": 200, "filename_sum": 1_921_470, "classes": EXPECTED_CAL_COUNTS}:
        raise ValueError(f"Калібрувальна вибірка не збігається з контролем ЛР4: {control}.")
    return selected, control


def image_transform(size):
    return transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])


def read_image(sample, transform):
    with Image.open(sample.path) as image:
        return transform(image.convert("RGB"))


def test_batches(samples, transform):
    for offset in range(0, len(samples), QUALITY_BATCH_SIZE):
        batch = samples[offset:offset + QUALITY_BATCH_SIZE]
        inputs = torch.stack([read_image(sample, transform) for sample in batch])
        labels = np.asarray([CLASSES.index(sample.class_name) for sample in batch])
        yield inputs, labels
