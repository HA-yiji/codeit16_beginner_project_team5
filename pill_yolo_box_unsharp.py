"""코드잇 AI 16기 · 알약 객체 검출 팀 실험

    python pill_yolo_box_unsharp.py --list-models
    python pill_yolo_box_unsharp.py --choose --member-name 팀원1
    python pill_yolo_box_unsharp.py --model yolo26m --member-name 오렌지 --device cuda:0
    python pill_yolo_box_unsharp.py --compare

실험 기본 모델은 yolo26m, 이미지 크기는 1280이다.
--box로 박스 Loss 가중치를, --unsharp-p로 Unsharp Masking 확률을 변경한다.
데이터 v4는 기존 --data-yaml 경로로 지정한다. 원본 이미지와 라벨은 변경하지 않는다.
각 실행의 검증 점수와 제출 CSV는 runs/<모델>/<실행 이름>/에 저장된다.
--submit을 명시하면 학습을 마친 후 해당 CSV를 Kaggle에 한 번 제출한다.
팀 데이터 준비와 설치 방법은 함께 제공되는 YOLO_TEAM_GUIDE.md에 있다.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import random
import re
import shutil
import subprocess
import sys
from collections import defaultdict
from contextlib import redirect_stdout
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

COMPETITION = "ai-16-object-detection"
DEFAULT_MODEL = "yolo26m"
# 공식 검출용 체크포인트에 실제로 있는 조합만 나열한다.
MODEL_FAMILIES = {
    "YOLO26": ("yolo26n", "yolo26s", "yolo26m", "yolo26l", "yolo26x"),
    "YOLO11": ("yolo11n", "yolo11s", "yolo11m", "yolo11l", "yolo11x"),
    "YOLOv8": ("yolov8n", "yolov8s", "yolov8m", "yolov8l", "yolov8x"),
    "YOLO12": ("yolo12n", "yolo12s", "yolo12m", "yolo12l", "yolo12x"),
    "YOLOv10": ("yolov10n", "yolov10s", "yolov10m", "yolov10b", "yolov10l", "yolov10x"),
    "YOLOv9": ("yolov9t", "yolov9s", "yolov9m", "yolov9c", "yolov9e"),
    "YOLOv5u": ("yolov5nu", "yolov5su", "yolov5mu", "yolov5lu", "yolov5xu"),
}
DETECTION_MODELS = tuple(model for models in MODEL_FAMILIES.values() for model in models)
FRAMEWORK_PACKAGES = ("torch", "torchvision", "ultralytics", "pycocotools")
BEST_RULE = "매 epoch 검증 예측을 팀 COCO mAP75–95로 평가하고 최고점의 첫 epoch를 선택"
PREPROCESSING = "팀 YOLO 라벨 좌표 대조, 원본 PNG 연결, Ultralytics detection 기본 학습 증강"
DEFAULT_EPOCHS, DEFAULT_BATCH, DEFAULT_LR = 35, 8, 0.001


def main(argv=None, runner=None, make_row=None):
    args = arguments(argv)
    if args.list_models:
        show_models()
        return
    if args.compare is not None:
        show_comparison(args.compare)
        return
    runner = runner or run_model
    if args.check_split:
        photos = image_rows(find_data_dir(args.data_dir) / "train_images")
        splits, excluded = load_dataset_split(args.split_csv_path, photos)
        print(f"학습 {len(splits['train'])}장 / 검증 {len(splits['val'])}장 / 제외 {excluded}")
        return

    # 1. CSV로 사진을 나누고 한 사진의 정답들을 모은다.
    train_rows, val_rows, test_rows, raw_ids = prepare_dataset(args)
    if len(test_rows) != 842:
        raise ValueError(f"대회 테스트 PNG는 842장입니다. 현재 {len(test_rows)}장입니다. 원본 test_images 경로를 확인하세요.")
    if args.audit_only:
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as tmp:
            prepare_yolo_data(train_rows, val_rows, args.data_yaml_path, Path(tmp) / "yolo_data")
        print("원본 정답과 팀 YOLO 라벨 대조 완료")
        return
    experiment_id = args.model + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    work = (args.out / experiment_id).resolve()
    work.mkdir(parents=True)
    prepare_yolo_data(train_rows, val_rows, args.data_yaml_path, work / "yolo_data")
    # 2. 학습한 모델의 최적 가중치로 검증 사진과 테스트 사진의 알약을 찾는다.
    import numpy as np
    import torch
    device = select_device(args.device, torch)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    print(f"시작 가중치 {args.weights} / 사용 장치 {device} / 결과 폴더 {work}", flush=True)
    # 컴퓨터별 절대경로·CSV 행 순서가 달라도 같은 사진 분할이면 같은 값이 나온다.
    split_names = {split: sorted(row["name"] for row in rows)
                   for split, rows in (("train", train_rows), ("val", val_rows))}
    args.split_id = hashlib.sha256(json.dumps(split_names, ensure_ascii=False).encode("utf-8")).hexdigest()
    save_config(work, args, experiment_id, device)
    val_predictions, test_predictions, stats = runner(args, train_rows, val_rows, test_rows, raw_ids, work, device)

    # 3. 정답이 있는 47장만 채점한다. predictions.json의 약 번호는 팀 class_id다.
    scores = evaluate(val_rows, val_predictions)
    image_ids = validation_ids(val_rows)
    save_json(work / "val_image_ids.json", image_ids)
    save_json(work / "classes.json", [dict(class_id=i, category_id=cid) for i, cid in enumerate(raw_ids)])
    save_json(work / "predictions.json", convert_predictions(val_rows, val_predictions, image_ids))
    metrics = dict(experiment_id=experiment_id, **scores, **stats, official_score=None,
                   num_eval_images=len(val_rows), num_inferred_images=len(val_predictions),
                   num_test_images=len(test_predictions), num_val_classes=len({cid for row in val_rows for cid in row["labels"]}), num_classes=len(raw_ids),
                   precision=None, recall=None, f1_score=None, ap_per_class=None, peak_gpu_memory_mb=None,
                   model_size_mb=Path(stats["best_weights_path"]).stat().st_size / 2**20)
    save_json(work / "metrics.json", metrics)
    print(f"검증 mAP50={scores['map50']:.4f}, mAP50–95={scores['map50_95']:.4f}, mAP75–95={scores['map75_95']:.4f}")

    # 4. 테스트 예측을 대회 CSV로 저장한다. --submit이면 이 파일을 한 번 제출한다.
    path = work / "submission.csv"
    write_submission(path, test_rows, test_predictions, raw_ids, make_row or submission_row)
    if args.submit:
        metrics["official_score"] = submit_to_kaggle(path, experiment_id)
        save_json(work / "metrics.json", metrics)


# 1. 팀 CSV가 지정한 사진을 사용하고, 흩어진 JSON을 사진 파일명으로 모은다.
def find_data_dir(data_dir):
    if data_dir is None:
        # 팀원이 이미 푼 원본과 기존 KaggleHub 캐시를 먼저 찾는다.
        for base in (Path.cwd(), Path(__file__).resolve().parent):
            for parent in (base, base / COMPETITION):
                local = parent / "sprint_ai_project1_data"
                if (local / "train_images").is_dir():
                    return local.resolve()
        cached = Path.home() / ".cache" / "kagglehub" / "competitions" / COMPETITION / "sprint_ai_project1_data"
        if (cached / "train_images").is_dir():
            return cached
        import kagglehub
        data_dir = kagglehub.competition_download(COMPETITION)
    root = Path(data_dir).expanduser().resolve()
    nested = root / "sprint_ai_project1_data"
    root = nested if nested.is_dir() else root
    if not (root / "train_images").is_dir():
        raise FileNotFoundError(f"원본 train_images 폴더가 없습니다: {root}. --data-dir에 원본 폴더를 지정하세요.")
    return root


def image_rows(folder):
    from PIL import Image

    photos = {}
    for image_path in sorted(folder.rglob("*")):
        if not image_path.is_file() or image_path.suffix.lower() != ".png":
            continue
        if image_path.name in photos:
            raise ValueError(f"같은 파일명의 사진이 둘 이상입니다: {image_path.name}")
        with Image.open(image_path) as image:
            width, height = image.size
        photos[image_path.name] = dict(name=image_path.name, path=image_path, width=width,
                                      height=height, boxes=[], labels=[])
    if not photos:
        raise FileNotFoundError(f"PNG가 없는 폴더: {folder}")
    return photos


def load_dataset_split(split_csv_path, photos):
    splits = {"train": [], "val": [], "exclude": []}
    groups = {"train": set(), "val": set()}
    seen, excluded = set(), {}
    with Path(split_csv_path).open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            name = Path(row["image_path"].strip().replace("\\", "/")).name
            split, group = row["split"].strip(), row["group"].strip()
            if name not in photos or name in seen or split not in splits or not group:
                raise ValueError(f"팀 CSV의 사진명·중복·분할·그룹을 확인하세요: {row}")
            seen.add(name)
            splits[split].append(photos[name])
            if split == "exclude":
                excluded[name] = row["reason"].strip()
            else:
                groups[split].add(group)
    if seen != set(photos) or groups["train"] & groups["val"]:
        raise ValueError("원본 사진과 CSV 목록이 다르거나 같은 그룹이 train/val 양쪽에 있습니다.")
    if [len(rows) for rows in splits.values()] != [184, 47, 1] or set(excluded.values()) != {"invalid_bbox"}:
        raise ValueError("팀 CSV 기준은 train 184장, val 47장, invalid_bbox 제외 1장입니다.")
    return splits, excluded


def load_annotations(folder, photos, excluded):
    # 각 JSON 내부 ID로 연결을 확인한 뒤 원본 약 ID를 저장한다. 팀 번호 변환은 마지막에 한 번 한다.
    aliases = defaultdict(set)
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.suffix.lower() != ".json":
            continue
        doc = json.loads(path.read_text(encoding="utf-8-sig"))
        image, = doc["images"]
        ann, = doc["annotations"]
        category, = doc["categories"]
        name = Path(image["file_name"].replace("\\", "/")).name
        raw_id = int(ann["category_id"])
        if name not in photos or str(ann["image_id"]) != str(image["id"]) or raw_id != int(category["id"]):
            raise ValueError(f"사진·주석·약 종류가 연결되지 않습니다: {path}")
        for label in (raw_id, category["name"], f"K-{raw_id:06d}", image.get("drug_N"),
                      image.get("dl_mapping_code"), image.get("dl_name")):
            if label is not None and str(label).strip():
                aliases[str(label).strip()].add(raw_id)
        if name in excluded:
            continue
        row = photos[name]
        if (row["width"], row["height"]) != (int(image["width"]), int(image["height"])):
            raise ValueError(f"PNG와 주석의 사진 크기가 다릅니다: {name}")
        bbox = ann["bbox"]
        if not isinstance(bbox, list) or len(bbox) != 4 or any(type(v) not in (int, float) for v in bbox):
            raise ValueError(f"상자 좌표에는 숫자 4개가 필요합니다: {path}")
        x, y, w, h = bbox
        if not (0 <= x < x + w <= row["width"] and 0 <= y < y + h <= row["height"]):
            raise ValueError(f"팀 사용 사진의 상자가 원본 범위를 벗어났습니다: {path}")
        row["boxes"].append([x, y, x + w, y + h])
        row["labels"].append(raw_id)
    return aliases


def load_class_mapping(class_mapping_path, data_yaml_path, aliases):
    """반환 목록의 위치는 팀 번호, 값은 대회 약 ID다. 팀 파일에 기록된 순서를 검증한다."""
    import yaml

    data_yaml = yaml.safe_load(Path(data_yaml_path).read_text(encoding="utf-8-sig"))
    mapping = json.loads(Path(class_mapping_path).read_text(encoding="utf-8-sig"))
    indices = {str(i) for i in range(56)}

    def ordered(values, allow_reverse=False):
        if isinstance(values, list) and len(values) == 56:
            return values
        if isinstance(values, dict):
            numbered = {str(k): v for k, v in values.items()}
            if set(numbered) != indices and allow_reverse:
                numbered = {str(v): k for k, v in values.items()}
            if len(values) == 56 and set(numbered) == indices:
                return [numbered[str(i)] for i in range(56)]
        raise ValueError("팀 번호 0~55에 맞는 56종의 클래스 목록을 확인하세요.")

    def raw_id(value):
        key = str(value).strip()
        if len(aliases.get(key, ())) != 1:
            raise ValueError(f"원본 JSON에서 팀 클래스 {key!r}에 해당하는 약 ID를 하나로 정할 수 없습니다.")
        return next(iter(aliases[key]))

    # 번호↔이름 표, 순서 있는 목록, class_id를 명시한 레코드형 표를 같은 순서로 읽는다.
    section_names = ("original_to_yolo", "yolo_to_original",
                     "class_to_id", "id_to_class", "class_to_idx", "idx_to_class", "class_names", "names",
                     "category_to_id", "category_id_to_class_id", "class_id_to_category_id", "classes", "class_map")
    sections = [mapping[k] for k in section_names if isinstance(mapping, dict) and k in mapping]
    decoded = []
    for section in sections or [mapping]:
        entries = ordered(section, allow_reverse=True)
        if any(isinstance(e, dict) and "class_id" in e for e in entries):
            ids = [str(e["class_id"]) if isinstance(e, dict) and "class_id" in e else "" for e in entries]
            if set(ids) != indices or (isinstance(section, dict) and ids != [str(i) for i in range(56)]):
                raise ValueError("class_map.json의 class_id 또는 바깥 번호가 일치하지 않습니다.")
            entries = sorted(entries, key=lambda e: int(e["class_id"]))
        ids_in_order = []
        for entry in entries:
            keys = ("category_id", "dl_mapping_code", "class_name", "name")
            labels = [entry[k] for k in keys if k in entry] if isinstance(entry, dict) else [entry]
            if not labels:
                raise ValueError("클래스 레코드에 약 종류 번호나 이름이 없습니다.")
            cid = raw_id(labels[0])
            for label in labels[1:]:
                key = str(label).strip()
                if key in aliases and cid not in aliases[key]:
                    raise ValueError(f"클래스 이름과 약 ID가 충돌합니다: {key}")
                aliases[key].add(cid)
            ids_in_order.append(cid)
        decoded.append(ids_in_order)
    raw_ids = [raw_id(name) for name in ordered(data_yaml["names"])]
    if (int(data_yaml.get("nc", 56)) != 56 or set(raw_ids) != set().union(*aliases.values()) or
            len(set(raw_ids)) != 56 or any(ids != raw_ids for ids in decoded)):
        raise ValueError("원본 약 종류, class_map.json, data.yaml의 약 번호 대응을 확인하세요.")
    return raw_ids


def prepare_dataset(args):
    import yaml

    # 변환된 YOLO 데이터와 클래스 번호 읽기
    data_yaml_path = Path(args.data_yaml_path).resolve()

    with open(data_yaml_path, encoding="utf-8-sig") as file:
        data_config = yaml.safe_load(file)

    names = data_config["names"]

    if isinstance(names, dict):
        ordered_names = [names[key] for key in sorted(names, key=int)]
    else:
        ordered_names = names

    raw_ids = [int(name) for name in ordered_names]
    num_classes = len(raw_ids)

    # data.yaml과 같은 폴더의 images, labels 사용
    yolo_data_dir = data_yaml_path.parent

    train_photos = image_rows(yolo_data_dir / "images" / "train")
    val_photos = image_rows(yolo_data_dir / "images" / "val")

    if set(train_photos) & set(val_photos):
        raise ValueError("train과 val에 같은 이미지 파일명이 있습니다.")

    # 기존 팀 함수가 사용하도록 YOLO 라벨을 픽셀 좌표로 읽기
    for split, photos in (("train", train_photos), ("val", val_photos)):
        labels_dir = yolo_data_dir / "labels" / split

        for name, row in photos.items():
            label_path = labels_dir / f"{Path(name).stem}.txt"

            if not label_path.is_file():
                raise FileNotFoundError(f"YOLO 라벨이 없습니다: {label_path}")

            with open(label_path, encoding="utf-8-sig") as file:
                for line in file:
                    values = line.split()

                    if not values:
                        continue

                    if len(values) != 5:
                        raise ValueError(f"YOLO 라벨 형식을 확인하세요: {label_path}")

                    class_id = int(values[0])
                    cx, cy, width, height = map(float, values[1:])

                    if not 0 <= class_id < num_classes:
                        raise ValueError(f"클래스 번호를 확인하세요: {label_path}")

                    image_width = row["width"]
                    image_height = row["height"]

                    x1 = (cx - width / 2) * image_width
                    y1 = (cy - height / 2) * image_height
                    x2 = (cx + width / 2) * image_width
                    y2 = (cy + height / 2) * image_height

                    row["boxes"].append([x1, y1, x2, y2])
                    row["labels"].append(class_id)

            if not row["labels"]:
                raise ValueError(f"정답이 비어 있습니다: {label_path}")

    train_rows = list(train_photos.values())
    val_rows = list(val_photos.values())

    # 대회 테스트 데이터는 기존 제공 폴더에서 가져오기
    root = find_data_dir(args.data_dir)
    args.data_dir = root
    test_rows = list(image_rows(root / "test_images").values())

    print(
        f"학습 {len(train_rows)}장 / 검증 {len(val_rows)}장 / "
        f"약 {num_classes}종 / 테스트 {len(test_rows)}장"
    )

    return train_rows, val_rows, test_rows, raw_ids


def team_label_paths(data_yaml_path):
    """옮겨 받은 팀 데이터도 한 기준 폴더에서 train과 val의 라벨을 함께 찾는다."""
    from pathlib import PureWindowsPath
    import yaml

    data_yaml_path = Path(data_yaml_path).expanduser().resolve()
    cfg = yaml.safe_load(data_yaml_path.read_text(encoding="utf-8-sig"))
    local_root = data_yaml_path.parent
    configured = Path(str(cfg.get("path") or ".").replace("\\", "/")).expanduser()
    entries = []
    for split in ("train", "val"):
        values = cfg[split] if isinstance(cfg[split], list) else [cfg[split]]
        entries.extend((split, Path(str(value).replace("\\", "/"))) for value in values)

    def moved_path(entry, split):
        # 다른 컴퓨터에서 만든 절대 경로도 같은 yolo_data 구조 안으로 옮겨 읽는다.
        if configured != Path(".") and entry.is_relative_to(configured):
            return local_root / entry.relative_to(configured)
        if entry.is_absolute() or PureWindowsPath(entry.as_posix()).drive:
            for index in range(len(entry.parts) - 2, -1, -1):
                if entry.parts[index:index + 2] == ("images", split):
                    return local_root.joinpath(*entry.parts[index:])
            return None
        return local_root / entry

    root = local_root
    locations = [moved_path(entry, split) for split, entry in entries]
    if not all(location is not None and location.exists() for location in locations):
        root = local_root / configured
        locations = [root / entry for _, entry in entries]
    if not all(location.is_dir() or location.is_file() for location in locations):
        raise FileNotFoundError(
            f"{data_yaml_path}의 train·val 경로를 함께 찾지 못했습니다. "
            "팀 변환 결과 전체를 준비하고 data.yaml의 path, train, val을 이 PC 기준으로 확인하세요."
        )

    def manifest_images(location, split):
        lines = location.read_text(encoding="utf-8-sig").splitlines()
        paths = [Path(line.strip().replace("\\", "/")) for line in lines if line.strip()]
        if root == local_root:
            relocated = []
            for path in paths:
                moved = moved_path(path, split) if path.is_absolute() or PureWindowsPath(path.as_posix()).drive else None
                relocated.append(moved if moved is not None else path)
            path_sets = [relocated, paths]
        else:
            path_sets = [paths]
        # 보통 목록 파일 옆을 기준으로 적는다. 기존 데이터 루트·작업 폴더 형식도 읽는다.
        for candidates in path_sets:
            for base in dict.fromkeys([location.parent, root, Path.cwd()]):
                images = [base / path for path in candidates]
                if all(image.is_file() or image.is_symlink() for image in images):
                    return images
        raise FileNotFoundError(f"사진 목록의 경로를 찾지 못했습니다: {location}")

    labels = {}
    for (split, _), location in zip(entries, locations, strict=True):
        images = location.rglob("*") if location.is_dir() else manifest_images(location, split)
        for image in images:
            if image.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp", ".bmp"}:
                continue
            # Ultralytics 규칙: 경로의 마지막 images/ 부분을 labels/로 바꾼다.
            path = Path("/labels/".join(image.as_posix().rsplit("/images/", 1))).with_suffix(".txt")
            if image.stem in labels and labels[image.stem] != path:
                raise ValueError(f"같은 사진명에 여러 팀 라벨이 있습니다: {image.stem}")
            labels[image.stem] = path
    return cfg["names"], labels


def prepare_yolo_data(train_rows, val_rows, data_yaml_path, folder):
    """팀 라벨을 원본과 대조한다. 최종 train/val 사진은 공통 CSV에서 고른다."""
    import errno
    from shutil import copyfile
    import numpy as np
    import yaml

    names, labels = team_label_paths(data_yaml_path)
    copy_images = False
    for split, rows in (("train", train_rows), ("val", val_rows)):
        image_dir, label_dir = folder / "images" / split, folder / "labels" / split
        image_dir.mkdir(parents=True)
        label_dir.mkdir(parents=True)
        for row in rows:
            stem = Path(row["name"]).stem
            if stem not in labels:
                raise ValueError(f"팀 변환 결과에 사진이 없습니다: {row['name']}")
            path = labels[stem]
            text = path.read_text(encoding="utf-8-sig")
            actual = [tuple(map(float, line.split())) for line in text.splitlines() if line.strip()]
            unique_labels = {tuple(np.float32(line)) for line in actual}
            if len(actual) != len(row["boxes"]) or len(unique_labels) != len(actual):
                raise ValueError(f"팀 라벨의 알약 개수 또는 중복을 확인하세요: {path}")
            for cid, cx, cy, w, h in actual:
                if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 < w <= 1 and 0 < h <= 1):
                    raise ValueError(f"상자 비율이 잘못됐습니다: {path}")
            for class_id, (x1, y1, x2, y2) in zip(row["labels"], row["boxes"], strict=True):
                width, height = row["width"], row["height"]
                expected = ((x1+x2)/(2*width), (y1+y2)/(2*height), (x2-x1)/width, (y2-y1)/height)
                for i, (cid, *coords) in enumerate(actual):
                    if cid == class_id and np.allclose(coords, expected, rtol=0, atol=0.000051):
                        actual.pop(i)  # 라벨의 기록 순서가 달라도 같은 알약이 한 번씩 대응되는지 확인
                        break
                else:
                    raise ValueError(f"원본 상자와 팀 변환 라벨의 위치 또는 클래스가 다릅니다: {path}")
            target = image_dir / row["name"]
            if not copy_images:
                try:
                    target.symlink_to(row["path"].resolve())
                except OSError as error:
                    unsupported = (errno.EPERM, errno.EACCES, errno.ENOSYS, getattr(errno, "ENOTSUP", -1))
                    if error.errno not in unsupported and getattr(error, "winerror", None) != 1314:
                        raise
                    copy_images = True
                    print("이 저장 위치에서 사진 링크를 만들 수 없어 원본 PNG를 실행 폴더로 복사합니다.")
            if copy_images:
                copyfile(row["path"], target)
            (label_dir / f"{stem}.txt").write_text(text, encoding="utf-8")
    data_yaml_path = folder / "data.yaml"
    local = dict(path=str(folder.resolve()), train="images/train", val="images/val", names=names)
    data_yaml_path.write_text(yaml.safe_dump(local, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return data_yaml_path


def train_options(yaml_path, epochs, batch_size):
    return dict(data=str(yaml_path), epochs=epochs, batch=batch_size, val=True)


def train_yolo(model, options):
    return model.train(**options)


def unsharp_augmentations(probability):
    # augmentations 옵션은 기존 Albumentations 목록을 대체하므로
    # 기본 증강(각 1%)을 유지한 채 Unsharp Masking만 추가한다.
    try:
        import albumentations as A
    except ImportError as error:
        raise RuntimeError("Unsharp Masking 실험에는 albumentations가 필요합니다. 팀 환경에 설치해 주세요.") from error

    return [
        A.Blur(p=0.01),
        A.MedianBlur(p=0.01),
        A.ToGray(p=0.01),
        A.CLAHE(p=0.01),
        A.UnsharpMask(p=probability),
    ]


def decode_output(boxes, labels, scores):
    return [(int(label), score, box) for box, label, score in zip(boxes, labels, scores, strict=True)]


def valid_predictions(objects, height, width):
    return [(cid, score, box) for cid, score, box in objects
            if 0 < score <= 1 and 0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height]


def collect_validation_batch(preds, batch, predictions, decode):
    """검증기가 이미 추론한 박스를 원본 이미지 픽셀 좌표로 복원한다."""
    from ultralytics.utils.ops import scale_boxes

    for i, (name, pred) in enumerate(zip(batch["im_file"], preds, strict=True)):
        name = Path(name).name
        if name in predictions:
            raise ValueError(f"검증 이미지가 중복되었습니다: {name}")
        height, width = batch["ori_shape"][i]
        boxes = scale_boxes(batch["img"].shape[2:], pred["bboxes"].float().clone(),
                            (height, width), ratio_pad=batch["ratio_pad"][i])
        objects = decode(boxes.tolist(), pred["cls"].tolist(), pred["conf"].tolist())
        predictions[name] = valid_predictions(objects, height, width)


def predict(model, rows, manifest, args, device, conf_threshold, decode=decode_output):

    # 텍스트 목록과 stream=True를 쓰면 테스트 842장을 배치 단위로 읽는다.
    manifest.write_text("".join(f"{row['path'].resolve()}\n" for row in rows), encoding="utf-8")
    results = model.predict(str(manifest), stream=True, imgsz=args.image_size, batch=args.batch_size,
                            conf=conf_threshold, max_det=args.max_detections, device=device, verbose=False, save=False)
    predictions = {}
    for result in results:
        boxes = result.boxes.cpu()
        height, width = result.orig_shape
        objects = decode(boxes.xyxy.tolist(), boxes.cls.tolist(), boxes.conf.tolist())
        predictions[Path(result.path).name] = valid_predictions(objects, height, width)
    return predictions


def run_model(args, train_rows, val_rows, test_rows, raw_ids, work, device, *,
              options_fn=train_options, fit=train_yolo, decode=decode_output):
    from time import perf_counter
    from ultralytics import YOLO

    model = YOLO(args.weights)
    if model.task != "detect":
        raise ValueError(f"선택한 가중치의 작업은 {model.task!r}입니다. 알약 상자 검출에는 detect 가중치가 필요합니다.")
    best_epoch = None
    best_score = -1.0
    history = work / "epoch_map75_95.csv"

    epoch_predictions = {}

    def attach_collector(trainer):
        validator = trainer.validator
        update_metrics = validator.update_metrics

        def update_and_collect(preds, batch):
            if validator.training:
                collect_validation_batch(preds, batch, epoch_predictions, decode)
            return update_metrics(preds, batch)

        validator.update_metrics = update_and_collect

    def start_validation(validator):
        if validator.training:
            epoch_predictions.clear()

    def record_best(trainer):
        nonlocal best_epoch, best_score
        epoch = trainer.epoch + 1
        last = Path(trainer.last)
        scores = evaluate(val_rows, epoch_predictions)
        epoch_predictions.clear()
        score = scores["map75_95"]
        if not math.isfinite(score):
            raise ValueError(f"{epoch} epoch의 검증 점수를 확인하세요: {score}")
        if score > best_score:
            best_path = last.with_name("best_map75_95.pt")
            temporary = best_path.with_suffix(".tmp")
            shutil.copyfile(last, temporary)
            temporary.replace(best_path)
            best_epoch, best_score = epoch, score
        with history.open("a", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=["epoch", "map50", "map50_95", "map75_95"])
            if file.tell() == 0:
                writer.writeheader()
            writer.writerow(dict(epoch=epoch, **scores))
        print(f"검증 mAP75–95 {score:.6f} | 최고 {best_score:.6f} ({best_epoch} epoch)", flush=True)

    model.add_callback("on_train_start", attach_collector)
    model.add_callback("on_val_start", start_validation)
    model.add_callback("on_model_save", record_best)
    started = perf_counter()
    options = options_fn(work / "yolo_data" / "data.yaml", args.epochs, args.batch_size)
    options.update(
    patience=0,
    imgsz=args.image_size,
    workers=args.num_workers,
    seed=args.seed,
    device=device,
    optimizer="AdamW",
    lr0=args.learning_rate,
    box=args.box,  # BBox Loss 가중치 (기본 7.5)
    conf=args.conf_threshold,
    max_det=args.max_detections,
    project=str(work),
    name="fit",
    plots=False,

    # 좌우 반전 확률은 실험별로 선택한다.
    fliplr=args.fliplr,
    flipud=0.0,
    hsv_h=0.015,
    hsv_s=0.7,
    hsv_v=0.4, 
    scale=0.5,
    translate=0.1,
    mosaic=1.0,
    degrees=0.0,
    shear=0.0,
    perspective=0.0,
    mixup=0.0,
    cutmix=0.0,
    copy_paste=0.0,
    multi_scale=0.0,
)
    # 학습 단계에서만 적용하며, 픽셀만 변환하므로 BBox 라벨은 그대로다.
    if args.unsharp_p > 0:
        options["augmentations"] = unsharp_augmentations(args.unsharp_p)
        print(f"Online Unsharp Masking: {options['augmentations'][-1]}", flush=True)
    fit(model, options)
    train_time_sec = perf_counter() - started
    best_path = Path(model.trainer.last).with_name("best_map75_95.pt")
    if best_epoch is None or not best_path.is_file():
        raise RuntimeError("mAP75–95 기준 체크포인트가 생성되지 않았습니다.")
    # 학습기가 메모리 부족 때 실제 배치를 조정한 경우도 팀 비교표에 남긴다.
    train_batch_size = getattr(model.trainer, "batch_size", args.batch_size)
    model = YOLO(str(best_path))
    started = perf_counter()
    val_predictions = predict(model, val_rows, work / "val.txt", args, device, args.conf_threshold, decode)
    inference_time_ms = (perf_counter() - started) * 1000 / len(val_rows)
    test_predictions = predict(model, test_rows, work / "test.txt", args, device, args.conf_threshold, decode)
    missing = [row for row in test_rows if not test_predictions[row["name"]]]
    if missing:
        for name, objects in predict(model, missing, work / "retry.txt", args, device, 0.0, decode).items():
            if objects:
                test_predictions[name] = [max(objects, key=lambda item: item[1])]
    return val_predictions, test_predictions, dict(
        best_epoch=best_epoch, best_epoch_map75_95=best_score, best_weights_path=str(best_path),
        train_time_sec=train_time_sec, inference_time_ms=inference_time_ms, train_batch_size=train_batch_size)


def validation_ids(rows):
    # 팀 번호가 확정되기 전 쓰는 규칙. 검증 사진 이름을 정렬한 뒤 1부터 매긴다.
    return {name: i for i, name in enumerate(sorted(row["name"] for row in rows), 1)}


def xywh(box):
    x1, y1, x2, y2 = box
    return [x1, y1, x2 - x1, y2 - y1]


def checked_objects(rows, predictions, image_ids):
    """같은 사진에서 나온 번호·점수·원본 상자가 함께 움직여야 한다."""
    import numpy as np

    if set(predictions) != set(image_ids):
        raise ValueError("예측 파일명 목록이 대상 사진 목록과 다릅니다.")
    for row in rows:
        for class_id, score, box in predictions[row["name"]]:
            x1, y1, x2, y2 = box
            if not (0 <= x1 < x2 <= row["width"] and 0 <= y1 < y2 <= row["height"]
                    and isinstance(class_id, (int, np.integer)) and 0 <= class_id < 118 and 0 <= score <= 1):
                raise ValueError(f"예측의 원본 좌표·번호·점수를 확인하세요: {row['name']}")
            yield image_ids[row["name"]], (int(class_id), float(score), box)


def convert_predictions(rows, predictions, image_ids):
    return [dict(image_id=image_id, class_id=class_id, bbox=xywh(box), score=score)
            for image_id, (class_id, score, box) in checked_objects(rows, predictions, image_ids)]


def evaluate(val_rows, predictions):
    """두 모델에 같은 COCO 채점기를 사용한다. 정답이 있는 검증 클래스만 평균에 들어간다."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    image_ids = validation_ids(val_rows)
    class_ids = sorted({cid for row in val_rows for cid in row["labels"]})
    records = convert_predictions(val_rows, predictions, image_ids)
    if not records:
        return dict(map50=0.0, map50_95=0.0, map75_95=0.0)
    annotations = []
    for row in val_rows:
        for class_id, box in zip(row["labels"], row["boxes"], strict=True):
            bbox = xywh(box)
            annotations.append(dict(id=len(annotations) + 1, image_id=image_ids[row["name"]],
                                    category_id=class_id, bbox=bbox, area=bbox[2] * bbox[3], iscrowd=0))
    detected = [dict(image_id=r["image_id"], category_id=r["class_id"], bbox=r["bbox"], score=r["score"])
                for r in records]
    with redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = dict(info={}, images=[dict(id=i) for i in image_ids.values()],
                          categories=[dict(id=i, name=str(i)) for i in class_ids], annotations=annotations)
        gt.createIndex()
        scorer = COCOeval(gt, gt.loadRes(detected), "bbox")
        scorer.evaluate()
        scorer.accumulate()
    precision = scorer.eval["precision"][:, :, :, 0, -1]  # 전체 크기, 최대 100개
    def average(values):
        return float(values[values >= 0].mean())
    return dict(map50=average(precision[0]), map50_95=average(precision), map75_95=average(precision[5:]))


def submission_row(annotation_id, image_id, prediction, raw_ids):
    class_id, score, box = prediction
    return [annotation_id, image_id, raw_ids[class_id], *xywh(box), score]


def write_submission(path, test_rows, predictions, raw_ids, make_row=submission_row):
    """테스트 사진 번호·원래 약 종류 번호·원본 픽셀 XYWH로 구성한 8열 CSV."""
    stems = {row["name"]: Path(row["name"]).stem for row in test_rows}
    if any(not stem.isascii() or not stem.isdecimal() for stem in stems.values()):
        raise ValueError("테스트 사진 파일명에는 숫자 image_id가 필요합니다.")
    image_ids = {name: int(stem) for name, stem in stems.items()}
    if len(set(image_ids.values())) != len(test_rows) or any(not predictions.get(name) for name in image_ids):
        raise ValueError("테스트 사진 번호에 중복이나 예측 누락이 있습니다.")
    csv_rows = [make_row(i, image_id, obj, raw_ids) for i, (image_id, obj)
                in enumerate(checked_objects(test_rows, predictions, image_ids), 1)]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["annotation_id", "image_id", "category_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h", "score"])
        writer.writerows(csv_rows)
    print(f"테스트 {len(test_rows)}장 → {path}", flush=True)


def submit_to_kaggle(path, experiment_id):
    cli = Path(sys.executable).with_name("kaggle.exe" if sys.platform == "win32" else "kaggle")
    if not cli.is_file():
        raise SystemExit("CSV 저장 완료. 이 가상환경에 python -m pip install 'kaggle>=2.2.5' six 가 필요합니다.")
    command = [str(cli), "competitions", "submit", COMPETITION, "-f", str(path), "-m", experiment_id, "--wait", "1800"]
    print("Kaggle에 제출하고 공개 점수를 기다리는 중입니다.", flush=True)
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(result.stdout, flush=True)
    path.with_name("kaggle_submission.log").write_text(result.stdout, encoding="utf-8")
    result.check_returncode()
    match = re.search(r"public\s+score\s*[:=]\s*([-+]?\d*\.?\d+(?:e[-+]?\d+)?)", result.stdout, re.I)
    return float(match.group(1)) if match else None


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def show_models():
    print("팀 알약 검출 · 선택 가능한 모델")
    print("YOLO26에서 n은 Nano, s는 Small, m은 Medium, l은 Large, x는 Extra Large입니다.")
    index = 1
    for family, models in MODEL_FAMILIES.items():
        labels = [f"{number:>2}) {name}" for number, name in enumerate(models, start=index)]
        print(f"{family:<8}  {'   '.join(labels)}")
        index += len(models)
    print("예: --model yolo26m    번호로 고르기: --choose    로컬 검출 가중치: --weights 파일.pt")


def model_name(value):
    name = value.strip().lower().removesuffix(".pt")
    if name not in DETECTION_MODELS:
        raise argparse.ArgumentTypeError(f"{value!r}을 목록에서 찾을 수 없습니다. --list-models로 이름을 확인하세요.")
    return name


def choose_model():
    show_models()
    while True:
        try:
            value = input(f"모델 번호 또는 이름 [Enter={DEFAULT_MODEL}, q=종료] > ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            raise SystemExit(0)
        if value.lower() in {"q", "quit"}:
            raise SystemExit(0)
        if value.isascii() and value.isdecimal() and len(value) <= 2:
            number = int(value)
            if 1 <= number <= len(DETECTION_MODELS):
                return DETECTION_MODELS[number - 1]
        try:
            return model_name(value or DEFAULT_MODEL)
        except argparse.ArgumentTypeError:
            print(f"1~{len(DETECTION_MODELS)} 중 번호 하나 또는 위에 표시된 모델 이름을 입력하세요.")


def select_device(requested, torch):
    if requested is None or requested == "auto":
        if torch.cuda.is_available():
            return "cuda:0"
        mps = getattr(torch.backends, "mps", None)
        return "mps" if mps is not None and mps.is_available() else "cpu"
    if requested == "cuda" or requested.isdecimal():
        requested = "cuda:" + ("0" if requested == "cuda" else requested)
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("현재 Python 환경에서 CUDA를 사용할 수 없습니다. 장치 확인 방법은 사용 설명서에 있습니다.")
    if requested == "mps":
        mps = getattr(torch.backends, "mps", None)
        if mps is None or not mps.is_available():
            raise SystemExit("현재 Python 환경에서 Apple GPU(mps)를 사용할 수 없습니다.")
    return requested


def show_comparison(root):
    """기존 실행과 새 실행의 config.json, metrics.json을 읽어 팀 검증 점수를 표시한다."""
    runs = []
    # 기본 runs/<모델>/<실행>과 --out으로 지정한 <폴더>/<실행> 두 형식을 읽는다.
    for pattern in ("*/metrics.json", "*/*/metrics.json"):
        for path in root.glob(pattern):
            config_path = path.with_name("config.json")
            if not config_path.is_file():
                continue
            try:
                config = json.loads(config_path.read_text(encoding="utf-8"))
                if not isinstance(config, dict):
                    raise ValueError("config.json이 설정 객체가 아닙니다.")
                if config.get("runner") != "pill_yolo_team" and config.get("model_name") not in DETECTION_MODELS:
                    continue
                metrics = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(metrics, dict):
                    raise ValueError("metrics.json이 점수 객체가 아닙니다.")
                config["display_batch"] = metrics.get("train_batch_size") or config.get("batch_size", "?")
                runs.append((float(metrics["map50_95"]), float(metrics["map50"]), config, path.parent))
            except (OSError, ValueError, KeyError, TypeError) as error:
                print(f"검증 기록을 읽을 수 없습니다: {path.parent} ({error})", file=sys.stderr)
    if not runs:
        print(f"저장된 YOLO 검증 점수를 찾을 수 없습니다: {root.resolve()}")
        return
    print("팀 로컬 검증 점수 (mAP50–95 높은 순)")
    split_ids = {config["split_id"] for _, _, config, _ in runs if config.get("split_id")}
    if len(split_ids) > 1:
        print("사진 분할이 다른 실험이 있습니다. split 열의 값이 같은 행끼리 비교하세요.")
    print("model     mAP50–95   mAP50  epochs  batch   size  seed  split     member  run")
    for map50_95, map50, config, folder in sorted(runs, key=lambda row: (-row[0], str(row[3]))):
        print(f"{config['model_name']:<8}  {map50_95:>7.4f}  {map50:>6.4f}  "
              f"{config.get('epochs', '?'):>6}  {config['display_batch']:>5}  "
              f"{config.get('image_size', '?'):>5}  {config.get('seed', '?'):>4}  "
              f"{(config.get('split_id') or '-')[:8]:<8}  {config.get('member_name') or '-'}  {folder}")


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--model", type=model_name, metavar="이름",
                           help="객체 검출 모델 이름. 예: yolo26m, yolo11s, yolov8s. 생략하면 yolo26m")
    selection.add_argument("--choose", action="store_true", help="목록에서 번호 또는 이름으로 학습 모델 선택")
    selection.add_argument("--weights", type=Path, metavar="파일.pt", help="직접 준비한 Ultralytics 호환 검출 가중치")
    parser.add_argument("--data-dir", type=Path, help="압축을 푼 대회 폴더. 생략 시 KaggleHub")
    parser.add_argument("--split-csv", "--split-csv-path", dest="split_csv_path", type=Path, help="팀 dataset_split.csv")
    parser.add_argument("--data-yaml", "--data-yaml-path", dest="data_yaml_path", type=Path, help="로컬 팀 변환 폴더의 data.yaml")
    parser.add_argument("--class-map", "--class-mapping-path", dest="class_mapping_path", type=Path, help="기본 위치는 data.yaml 옆")
    parser.add_argument("--member-name", help="비교표와 실험 기록에 표시할 팀원 이름")
    parser.add_argument("--device", help="기본값 auto. CUDA, Apple GPU, CPU 순으로 선택. 직접 지정 예: cuda:0, mps, cpu")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", "--batch", dest="batch_size", type=int, default=DEFAULT_BATCH)
    parser.add_argument("--image-size", "--size", dest="image_size", type=int, default=1280)
    parser.add_argument("--learning-rate", "--lr", dest="learning_rate", type=float, default=DEFAULT_LR)
    parser.add_argument("--box", type=float, default=7.5, help="BBox Loss 가중치 (기본 7.5, 실험 10.0)")
    parser.add_argument("--unsharp-p", type=float, default=0.0, help="학습 Unsharp Masking 확률 (0~1, 실험 0.3)")
    parser.add_argument("--fliplr", type=float, default=0.0, help="학습 이미지 좌우 반전 확률 (0~1)")
    parser.add_argument("--num-workers", "--workers", dest="num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--conf-threshold", type=float, default=0.001)
    parser.add_argument("--max-detections", type=int, default=100)
    parser.add_argument("--out", type=Path, help="실행 폴더를 담을 위치. 기본값 runs/<모델>")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list-models", action="store_true", help="데이터나 가중치 다운로드 없이 모델 번호·이름 출력")
    mode.add_argument("--compare", type=Path, nargs="?", const=Path("runs"), metavar="폴더",
                      help="저장된 팀 검증 결과를 비교한다. 기본 검색 폴더는 runs")
    mode.add_argument("--check-split", action="store_true", help="분할표만 확인")
    mode.add_argument("--audit-only", action="store_true", help="정답·분할·번호 일치 여부까지 확인")
    mode.add_argument("--submit", action="store_true", help="학습 후 Kaggle에 1회 제출하고 공개 점수 조회")
    args = parser.parse_args(argv)
    if not math.isfinite(args.box) or args.box <= 0:
        parser.error("--box는 유한한 양수여야 합니다.")
    if not 0 <= args.unsharp_p <= 1:
        parser.error("--unsharp-p는 0~1 사이여야 합니다.")
    if not 0 <= args.fliplr <= 1:
        parser.error("--fliplr는 0~1 사이여야 합니다.")
    if args.compare is not None or args.list_models:
        return args
    if args.weights:
        path = args.weights.expanduser().resolve()
        if path.suffix.lower() != ".pt" or not path.is_file():
            parser.error(f"--weights에는 실제로 존재하는 로컬 .pt 파일이 필요합니다: {path}")
        # best.pt처럼 이름이 같은 팀원 파일도 내용이 다르면 별도 모델로 기록한다.
        digest = hashlib.sha256()
        with path.open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)
        args.weights_sha256 = digest.hexdigest()
        stem = re.sub(r"[^\w.-]+", "_", path.stem).strip("._") or "weights"
        args.model = f"local_{stem[:64]}_{args.weights_sha256[:8]}"
        args.weights = str(path)
        args.weights_source = "local"
    else:
        args.model = choose_model() if args.choose else args.model or DEFAULT_MODEL
        args.weights = f"{args.model}.pt"
        args.weights_source = "preset"
    if args.out is None:
        args.out = Path("runs") / args.model
    if min(args.epochs, args.batch_size, args.image_size, args.max_detections) < 1 or args.num_workers < 0:
        parser.error("학습 횟수·배치·해상도·최대 탐지 수는 양수여야 하고 작업자 수는 0 이상입니다.")
    if not 0 <= args.conf_threshold < 1 or not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("신뢰도는 [0,1), 학습률은 유한한 양수여야 합니다.")
    here = Path(__file__).resolve().parent
    def nearby(name):
        return Path(name) if Path(name).is_file() else here / name
    args.split_csv_path = (args.split_csv_path or nearby("dataset_split.csv")).expanduser().resolve()
    if not args.check_split:
        folder = args.class_mapping_path.expanduser().parent if args.class_mapping_path else None
        yaml_path = args.data_yaml_path or (folder / "data.yaml" if folder else nearby("data.yaml"))
        if not args.data_yaml_path and not folder and not yaml_path.is_file():
            yaml_path = nearby("yolo_data/data.yaml")
        args.data_yaml_path = yaml_path.expanduser().resolve()
        args.class_mapping_path = (args.class_mapping_path or args.data_yaml_path.with_name("class_map.json")).expanduser().resolve()
    for required in ([args.split_csv_path] if args.check_split else [args.split_csv_path, args.data_yaml_path, args.class_mapping_path]):
        if not required.is_file():
            parser.error(f"팀 파일을 찾을 수 없습니다: {required}. --split-csv, --data-yaml, --class-map 경로를 확인하세요.")
    return args


def save_config(work, args, experiment_id, device):
    import torch
    try:
        git_commit = subprocess.check_output(["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
                                             text=True, stderr=subprocess.DEVNULL).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        git_commit = None
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update(experiment_id=experiment_id, runner="pill_yolo_team", model_name=args.model, pretrained_weights=args.weights,
                  optimizer_name="AdamW", preprocessing=PREPROCESSING, best_model_selection=BEST_RULE,
                  device=device, gpu_name=torch.cuda.get_device_name(device) if device.startswith("cuda") else None,
                  framework_version={pkg: version(pkg) for pkg in FRAMEWORK_PACKAGES}, git_commit=git_commit)
    # 기본 증강도 Albumentations 설치 여부에 따라 달라지므로 버전을 함께 기록한다.
    try:
        config["framework_version"]["albumentations"] = version("albumentations")
    except PackageNotFoundError:
        config["framework_version"]["albumentations"] = None
    if args.unsharp_p > 0:
        config["preprocessing"] += "; 학습 중 Unsharp Masking 추가"
        config["unsharp_transform"] = repr(unsharp_augmentations(args.unsharp_p)[-1])
    save_json(work / "config.json", config)


if __name__ == "__main__":
    main()
