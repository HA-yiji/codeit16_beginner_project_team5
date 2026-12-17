"""확장 알약 데이터로 YOLO를 학습하고 검증 점수와 과적합 점검 그래프를 저장한다 (정밀 박스 회귀·타겟 오버샘플링·HFlip TTA 확장본).

프로젝트 루트에서 이 파일 하나로 실행한다. (기존 pill_yolo_combined.py와 100% 호환되는 독립 파일)
  .venv/bin/python YOLO_TEAM_START/pill_yolo_combined_precision.py --dataset-dir ./datasets_v4 --audit-only
  .venv/bin/python YOLO_TEAM_START/pill_yolo_combined_precision.py --dataset-dir ./datasets_v4 --model yolo26s --image-size original --epochs 100 --patience 25 --batch-size 8 --freeze 5 --scale 0.05 --translate 0.02 --mosaic 0 --hsv-h 0.005 --hsv-s 0.25 --hsv-v 0.2 --box-loss 10.0 --dfl-loss 2.0 --cls-loss 0.5 --tta-hflip --device cuda:0 --out ./runs_combined_v4
  .venv/bin/python YOLO_TEAM_START/pill_yolo_combined_precision.py --compare runs_combined_v4
  .venv/bin/python YOLO_TEAM_START/pill_yolo_combined_precision.py --make-submission runs_combined_v4/<모델>/<실행> --tta-hflip
  .venv/bin/python YOLO_TEAM_START/pill_yolo_combined_precision.py --validate-post-nms runs_combined_v4/<모델>/<실행> --dataset-dir ./datasets_v4 --device cuda:0
  .venv/bin/python YOLO_TEAM_START/pill_yolo_combined_precision.py --report runs_combined_v4/<모델>/<실행>

확장 데이터 폴더에는 images/{train,val}, labels/{train,val}, data.yaml, class_map.json과 분할 CSV가 필요하다.
--image-size original은 원본 긴 변을 읽어 기본적으로 직사각형 학습을 켠다. 숫자를 쓸 때는 --rect로 직사각형 학습을 선택한다.
--geometry-augment를 추가하면 원본 긴 변(imgsz)은 유지하고 정사각형 학습(rect=False)에서 YOLO 기본 기하 증강을 사용한다.
기본 preset에서는 멀티스케일을 끈다. --rect와 동시에 사용할 수 없다.
--image-size original --square는 증강을 복원하지 않고 정사각형 입력만 선택한다.
개별 증강: --scale, --translate, --degrees, --shear, --perspective, --fliplr, --flipud,
--mosaic, --mixup, --cutmix, --hsv-h, --hsv-s, --hsv-v, --bgr, --multi-scale. 0은 해당 변형을 끄고,
명시한 값만 기존 original 제한 또는 geometry-augment preset/숫자 모드보다 우선한다.
original에서 mosaic/mixup/cutmix를 양수로 요청하면 정사각형 모드로 전환한다 (--rect와 충돌 시 오류).
--close-mosaic N은 예정된 마지막 N에폭에서 혼합 증강을 끈다. --mosaic-off-after N은 처음 N에폭 후 끈다.
예: --epochs 100 --patience 10 --mosaic 0.2 --mosaic-off-after 8 → 9번째부터 혼합 증강 종료 예정.
두 종료 옵션은 동시 사용 불가. --close-mosaic 0은 자동 종료 안 함 (mosaic 자체 OFF는 --mosaic 0).
--copy-paste 0은 가능하지만 이 bbox 전용 데이터에서는 양수 불가 (polygon 필요).
--no-albumentations는 선택적 Albumentations 변환을 제외 (지원하는 Ultralytics 버전 필요).
--plots는 증강된 학습 배치 등 Ultralytics 자체 그림을 추가 저장 (기본 OFF).
config.json에 요청값·Trainer 초기 설정·혼합 증강 종료 관측 상태를 기록하고 비교표/보고서에 표시한다.
--patience는 검증 성능 개선이 없는 에포크의 조기 종료 대기 횟수다 (기본 20, 0이면 조기 종료 끔).
기본 결과 폴더는 runs_combined/<모델>/<실행>/이다. fit/results.csv에는 에포크마다 측정한 손실과 검증 점수,
metrics.json에는 best.pt의 팀 mAP와 해당 에포크의 Ultralytics 검증 Precision·Recall이 저장된다.
--train-eval-every (기본 0=끄기, 예: 5=켜기): 첫/실제 마지막/간격 에포크 체크포인트를 학습 후 동일 가중치로 train·val 공통 클래스 COCO mAP 진단.
추가 진단은 diagnostic_metrics.csv, diagnostic_summary.json에 별도 기록한다. 임시 가중치 복사 시간은 학습 시간에 포함하고 진단 추론 시간은 제외한다.
그래프는 프로젝트 루트의 overfit_report/<대상 이름>__<생성 시각>/index.html에 저장한다.
--compare는 결과 폴더에 comparison.csv도 만든다.
학습 후 대회 test_images를 찾으면 best.pt로 추론해 실행 폴더의 submission.csv를 생성한다.
--make-submission은 완료된 실행의 제출 파일을 만들며, --report는 저장된 기록으로 HTML을 다시 만든다.
최종 best.pt 검증 및 제출 추론의 클래스 비구분 추가 NMS는 기본 비활성화한다.
--post-nms-iou로 조정하고 --no-post-nms로 끈다. 기존 학습/에포크 검증/최고 가중치 선택은 유지한다.
--validate-post-nms는 저장된 best.pt로 검증 데이터만 한 번 추론해 추가 NMS 전후의 팀 점수를 비교한다.
실행폴더를 생략하면 --out(기본 runs_combined)에서 현재 데이터·분할과 일치하는 YOLO 실행 중
저장된 팀 검증 mAP50–95가 가장 높은 최고 가중치를 자동 선택한다.
기존 실행의 제출 재생성은 저장된 post_nms_iou를 따르며, 기록이 없는 구버전 실행은 추가 NMS 없이 추론한다.
기존 제출 CSV/메타데이터가 있으면 submission_regenerated/<시각>/에 새 결과를 저장한다.
최종 검증 예측은 validation_predictions.json에 저장하며 오류 분석기에서 재사용할 수 있다.
보고서를 만들 때마다 overfit_report 바로 아래에 새 폴더를 생성한다.
--report runs_combined는 YOLO와 Faster R-CNN의 P/R을 함께 표시하고 계산 방식도 구분한다.
Faster R-CNN 실행에 lr_used 기록이 있으면 실제 사용한 학습률의 변화도 표시한다.
테스트 사진은 프로젝트와 KaggleHub 캐시에서 찾는다. 위치가 다르면 --test-dir로 직접 지정한다.
에포크별 시간은 epoch_times.csv, 전체 시간 요약은 timing.json에 매 에포크 저장한다.
시간은 첫 학습 에포크 시작~마지막 에포크의 검증·가중치 저장까지이며 준비와 종료 후 재평가·제출·보고서는 제외한다.
동결 실험: --freeze 0(기본, 사용자 동결 없음), --freeze 5(0~4번), --freeze 0,3,5(선택 블록),
--freeze-layers 5(5번만), --freeze 11 --unfreeze-after 5(1~5에폭 동결, 6에폭부터 해제).
--list-layers --model yolo26n은 데이터셋 없이 실제 블록 번호를 출력한다. 모델별 구조는 다를 수 있다.
동결 해제는 한 번의 학습 안에서 실행하며 기존 optimizer, scheduler, 조기 종료, best 선택을 유지한다.
동결 실제 상태·파라미터 수·CUDA 학습 peak 메모리는 freeze_summary.json, freeze_epochs.csv, config.json/metrics.json,
--compare의 comparison.csv 및 --report의 summary.csv/index.html에서 확인한다. 구버전 미기록은 0으로 추정하지 않는다.
정밀 회귀 추가 기능:
  1) --box-loss, --dfl-loss, --cls-loss: 박스 위치(IoU)·DFL·분류 손실 가중치 직접 조정 (예: --box-loss 10.0 --dfl-loss 2.0 --cls-loss 0.5)
  2) --optimizer, --lr0, --lrf, --cos-lr, --warmup-epochs: 1단계 학습 및 2단계 저학습률 정밀 파인튜닝 지원
  3) --focus-classes, --focus-repeat: 특정 원본 약 ID(category_id)가 포함된 train 이미지를 N배 복제 오버샘플링 (원본 파일 무수정)
  4) --tta-hflip / --no-tta-hflip: 최종 검증 및 제출 추론에서 원본 + 좌우 반전(Horizontal Flip) 박스 좌표를 신뢰도 가중 평균(WBF 원리)하여 1~3px 위치 떨림 상쇄
"""
import argparse
import base64
import csv
import hashlib
import html
import io
import json
import math
import os
import re
import sys
from collections import Counter
from pathlib import Path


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
# DEFAULT_LR = 0.001
DEFAULT_POST_NMS_IOU = None  # 추가 NMS 기본 OFF; YOLO 자체 후처리는 그대로
USE_SAVED_POST_NMS = object()  # CLI에서 생략과 명시적 비활성화(None)를 구별한다.
USE_SAVED_TTA_HFLIP = object()  # CLI에서 생략 시 저장된 config의 tta_hflip(없으면 False)을 따른다.
SUPPORTED_OPTIMIZERS = ("auto", "SGD", "Adam", "AdamW", "NAdam", "RAdam", "RMSProp")
DEFAULT_UNSHARP_RADIUS = 1.5
DEFAULT_UNSHARP_PERCENT = 120
DEFAULT_UNSHARP_THRESHOLD = 3


def normalize_unsharp_config(spec):
    """저장된 config 또는 CLI 인자로부터 Unsharp Masking 설정을 정규화한다."""
    if not spec or not isinstance(spec, dict) or not spec.get("enabled"):
        return dict(enabled=False, radius=DEFAULT_UNSHARP_RADIUS,
                    percent=DEFAULT_UNSHARP_PERCENT, threshold=DEFAULT_UNSHARP_THRESHOLD)
    radius = float(spec.get("radius", DEFAULT_UNSHARP_RADIUS))
    percent = int(spec.get("percent", DEFAULT_UNSHARP_PERCENT))
    threshold = int(spec.get("threshold", DEFAULT_UNSHARP_THRESHOLD))
    if not math.isfinite(radius) or radius <= 0 or percent <= 0 or threshold < 0:
        raise ValueError(f"유효하지 않은 Unsharp Masking 설정입니다: {spec}")
    return dict(enabled=True, radius=radius, percent=percent, threshold=threshold)


def apply_unsharp_image_file(src, dst, unsharp_cfg):
    """원본 이미지를 읽어 Unsharp Masking을 적용한 뒤 무손실 저장한다 (원본 파일은 절대 변경하지 않음)."""
    from PIL import Image, ImageFilter

    cfg = normalize_unsharp_config(unsharp_cfg)
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src) as img:
        mode = img.mode
        work_img = img.convert("RGB") if mode not in ("RGB", "RGBA", "L") else img.copy()
        filt = ImageFilter.UnsharpMask(radius=cfg["radius"], percent=cfg["percent"], threshold=cfg["threshold"])
        if work_img.mode == "RGBA":
            r, g, b, a = work_img.split()
            rgb = Image.merge("RGB", (r, g, b)).filter(filt)
            sharpened = Image.merge("RGBA", (*rgb.split(), a))
        else:
            sharpened = work_img.filter(filt)
        save_kwargs = {"compress_level": 1} if dst.suffix.lower() == ".png" else {}
        sharpened.save(dst, **save_kwargs)


def parse_focus_classes(value):
    """쉼표 또는 공백으로 구분한 원본 알약 category_id 목록을 파싱한다."""
    tokens = [part.strip() for part in re.split(r"[,\s]+", value.strip()) if part.strip()]
    if not tokens or not all(tok.isdecimal() for tok in tokens):
        raise argparse.ArgumentTypeError("--focus-classes에는 양의 정수 원본 약 번호(category_id) 목록을 지정하세요. 예: 41149,33009,13004")
    return sorted({str(int(tok)) for tok in tokens}, key=int)


def positive_float_argument(name, value):
    try:
        parsed = float(value)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError(f"{name}에는 유한한 양수가 필요합니다.") from error
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError(f"{name}는 0보다 큰 유한한 숫자여야 합니다.")
    return parsed


def nonnegative_float_argument(name, value):
    try:
        parsed = float(value)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError(f"{name}에는 0 이상의 숫자가 필요합니다.") from error
    if not math.isfinite(parsed) or parsed < 0:
        raise argparse.ArgumentTypeError(f"{name}는 0 이상의 유한한 숫자여야 합니다.")
    return parsed


def parse_optimizer_name(value):
    cleaned = value.strip()
    matched = next((opt for opt in SUPPORTED_OPTIMIZERS if opt.lower() == cleaned.lower()), None)
    if matched is None:
        raise argparse.ArgumentTypeError(f"--optimizer는 {', '.join(SUPPORTED_OPTIMIZERS)} 중 하나여야 합니다.")
    return matched


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff", ".mpo"}


def combined_class_names(root):
    import yaml

    cfg = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8-sig"))
    for split in ("train", "val"):
        if Path(str(cfg.get(split, "")).replace("\\", "/")) != Path("images", split):
            raise ValueError(f"data.yaml의 {split} 항목을 확인하세요. 이 묶음의 폴더는 images/{split}입니다.")
    paths = root / "class_map.json"
    mapping = json.loads(paths.read_text(encoding="utf-8-sig"))
    try:
        cfg_names = cfg["names"]
        pairs = enumerate(cfg_names) if isinstance(cfg_names, list) else cfg_names.items()
        names = {int(index): str(value) for index, value in pairs}
        original = {str(key): int(value) for key, value in mapping["original_to_yolo"].items()}
        reverse = {int(key): str(value) for key, value in mapping["yolo_to_original"].items()}
        if (not names or len(names) != len(cfg_names) or set(names) != set(range(len(names)))
                or len(set(names.values())) != len(names) or not all(v.isdecimal() for v in names.values())
                or int(cfg.get("nc", len(names))) != len(names)
                or names != reverse or {v: k for k, v in names.items()} != original):
            raise ValueError
    except (AttributeError, TypeError, KeyError, ValueError) as error:
        raise ValueError("data.yaml의 클래스 번호와 class_map.json의 양방향 원본 약 ID가 일치하는지 확인하세요.") from error
    return names


def read_combined_split(root, split_csv):
    if split_csv is None:
        candidates = [p for p in (root / "dataset_split.csv", root / "dataset_split(1).csv") if p.is_file()]
        if not candidates:
            raise FileNotFoundError(f"{root}에 새 분할표를 넣거나 --split-csv로 경로를 지정하세요.")
        if len(candidates) == 2 and candidates[0].read_bytes() != candidates[1].read_bytes():
            raise ValueError("묶음 폴더에 서로 다른 분할표 두 개가 있습니다. --split-csv로 이번 분할표를 지정하세요.")
        split_csv = candidates[0]
    path = Path(split_csv).expanduser().resolve()
    rows, group_split = {}, {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not {"image_path", "group", "split"} <= set(reader.fieldnames or []):
            raise ValueError(f"{path}: image_path, group, split 열이 필요합니다.")
        for number, row in enumerate(reader, 2):
            source = Path((row["image_path"] or "").strip().replace("\\", "/"))
            split, group = (row["split"] or "").strip(), (row["group"] or "").strip()
            if split not in {"train", "val"} or not group or not source.stem:
                raise ValueError(f"{path}:{number}의 사진 경로·그룹·분할을 확인하세요.")
            if source.stem in rows:
                raise ValueError(f"분할표에서 파일명이 겹쳐 출처를 구분할 수 없습니다: {source.name}")
            if group_split.setdefault(group, split) != split:
                raise ValueError(f"같은 group이 학습·검증에 모두 들어갑니다: {group}")
            rows[source.stem] = (split, group, source.as_posix())
    if {row[0] for row in rows.values()} != {"train", "val"}:
        raise ValueError("분할표에 학습과 검증 사진이 각각 있어야 합니다.")
    return path, rows


def combined_boxes(content, path, num_classes):
    boxes, seen, repeats = [], set(), 0
    # 소수점 반올림으로 경계 상자가 아주 조금 벗어난 경우를 허용한다.
    tol = 0.00005
    for number, line in enumerate(content.decode("utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            cls, cx, cy, width, height = map(float, line.split())
            if (not cls.is_integer() or not 0 <= cls < num_classes
                    or not all(math.isfinite(n) for n in (cx, cy, width, height))
                    or not (0 < width <= 1 + tol and 0 < height <= 1 + tol)
                    or min(cx - width/2, cy - height/2) < -tol
                    or max(cx + width/2, cy + height/2) > 1 + tol):
                raise ValueError
        except ValueError as error:
            raise ValueError(f"{path}:{number}: 클래스 번호와 정규화한 중심 x, 중심 y, 폭, 높이 5개를 확인하세요: {line}") from error
        box = (int(cls), cx, cy, width, height)
        if box in seen:
            repeats += 1
        else:
            boxes.append(box)
            seen.add(box)
    return boxes, repeats


def inspect_bundle(root, split_csv=None, *, include_train=False):
    """원본을 수정하지 않고 입력 묶음을 확인한다. 번호표, 검사 결과, 팀 채점기에 넘길 검증 정답을 반환한다."""
    from PIL import Image

    root = Path(root).expanduser().resolve()
    names = combined_class_names(root)
    split_csv, rows = read_combined_split(root, split_csv)
    splits, sample_hashes, matched, image_hashes = {}, [], set(), {}
    val_rows, train_rows = [], []
    split_filenames = {"train": set(), "val": set()}
    sources = {split: Counter() for split in ("train", "val")}
    for split in ("train", "val"):
        image_dir, label_dir = root / "images" / split, root / "labels" / split
        if not image_dir.is_dir() or not label_dir.is_dir():
            raise FileNotFoundError(f"사진·라벨 폴더를 확인하세요: {image_dir} / {label_dir}")
        labels = {p.relative_to(label_dir) for p in label_dir.rglob("*.txt") if p.is_file()}
        sizes, class_counts, groups = Counter(), Counter(), set()
        image_count = empty = repeat_labels = 0
        images = sorted(p for p in image_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        for image in images:
            relative = image.relative_to(image_dir)
            key = image.stem
            if key not in rows:
                # 팀 변환기가 원본명 앞에 출처를 붙인 경우에도 원본 한 장에만 대응해야 한다.
                candidates = [stem for stem in rows if key.endswith(stem)]
                if len(candidates) != 1:
                    raise ValueError(f"분할표의 원본 파일명과 연결할 수 없습니다: {image.name} (후보 {len(candidates)}개). "
                                     "변환기에서 파일명을 바꿨다면 원본명↔저장명 대응표가 필요합니다.")
                key = candidates[0]
            expected, group, source = rows[key]
            if split != expected or key in matched:
                raise ValueError(f"사진이 다른 분할에 있거나 두 번 연결되었습니다: {image} (CSV: {expected})")
            matched.add(key)
            label = relative.with_suffix(".txt")
            if label not in labels:
                raise FileNotFoundError(f"사진과 짝인 라벨을 찾지 못했습니다: {label_dir / label}")
            labels.remove(label)
            content = image.read_bytes()
            img_hash = hashlib.sha256(content).hexdigest()
            prior = image_hashes.setdefault(img_hash, (split, image.name))
            if prior[0] != split:
                raise ValueError(f"학습·검증에 내용이 완전히 같은 사진이 있습니다: {prior[1]} / {image.name}")
            try:
                with Image.open(io.BytesIO(content)) as opened:
                    opened.load()
                    img_w, img_h = opened.size
                    sizes[f"{img_w}x{img_h}"] += 1
            except (OSError, ValueError) as error:
                raise ValueError(f"사진을 읽지 못했습니다: {image}") from error
            label_bytes = (label_dir / label).read_bytes()
            boxes, repeats = combined_boxes(label_bytes, label_dir / label, len(names))
            class_counts.update(box[0] for box in boxes)
            if split == "val" or include_train:
                if image.name in split_filenames[split]:
                    raise ValueError(f"팀 채점기에 같은 {split} 파일명이 두 개 들어갑니다: {image.name}")
                split_filenames[split].add(image.name)
                xyxy = [[max(0., cx - w/2)*img_w, max(0., cy - h/2)*img_h,
                         min(1., cx + w/2)*img_w, min(1., cy + h/2)*img_h]
                        for _, cx, cy, w, h in boxes]
                if any(left >= right or top >= bottom for left, top, right, bottom in xyxy):
                    raise ValueError(f"사진 안에 영역이 없는 정답 상자가 있습니다: {label_dir / label}")
                (val_rows if split == "val" else train_rows).append(dict(name=image.name, path=image, width=img_w, height=img_h,
                                     labels=[box[0] for box in boxes], boxes=xyxy))
            empty += not boxes
            repeat_labels += repeats
            image_count += 1
            groups.add(group)
            sources[split][Path(source).parts[0]] += 1
            sample_hashes.append((source, relative.as_posix(), img_hash, hashlib.sha256(label_bytes).hexdigest()))
        if labels:
            raise ValueError(f"{label_dir}에 짝이 없는 라벨 {len(labels)}개가 있습니다. 예: {min(labels)}")
        splits[split] = dict(images=image_count, labels=image_count, empty_labels=empty, duplicate_label_rows=repeat_labels,
                             objects=sum(class_counts.values()), classes=len(class_counts), class_objects=dict(sorted(class_counts.items())),
                             groups=len(groups), sizes=dict(sorted(sizes.items())))
    missing = rows.keys() - matched
    if missing:
        raise FileNotFoundError(f"분할표에만 있고 실제 폴더에는 없는 사진 {len(missing)}장. 예: {min(missing)}")
    # 데이터 위치가 다른 PC에서도 같은 자료에 같은 식별값이 나온다.
    def digest(obj):
        return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    split_id = digest(sorted(rows.values()))
    train_ids, val_ids = set(splits["train"]["class_objects"]), set(splits["val"]["class_objects"])
    audit = dict(dataset_root=str(root), yaml_path=str(root / "data.yaml"), class_map_path=str(root / "class_map.json"),
                 split_csv_path=str(split_csv), split_id=split_id, dataset_id=digest([split_id, names, sorted(sample_hashes)]),
                 num_classes=len(names), splits=splits, source_counts={k: dict(v) for k,v in sources.items()},
                 class_ids_train_only=sorted(train_ids - val_ids), class_ids_val_only=sorted(val_ids - train_ids))
    return names, audit, {"train": train_rows, "val": val_rows} if include_train else val_rows


def local_training_yaml(root, work, names, *, focus_category_ids=None, focus_repeat=1, unsharp_cfg=None):
    """사진 파일은 연결(또는 Unsharp 활성화 시 실행 폴더 안에만 전처리 사본 생성)하고 작은 라벨만 복사한다.
    Ultralytics가 만드는 캐시는 실행별로 분리한다.

    focus_category_ids와 focus_repeat(>1)가 주어지면 해당 원본 약 ID(category_id)가 등장하는 train 사진/라벨만
    실행 전용 yolo_data/train 내부에 별칭 심볼릭 링크·라벨 복사본으로 추가해 원본 데이터셋 수정 없이 오버샘플링한다.
    val 분할은 절대 변경하지 않는다.
    """
    from concurrent.futures import ThreadPoolExecutor
    from time import perf_counter
    import shutil
    import yaml

    unsharp = normalize_unsharp_config(unsharp_cfg)
    reverse_map = {str(orig): int(cid) for cid, orig in names.items()}
    focus_yolo_ids = set()
    if focus_category_ids:
        unknown = [cat for cat in focus_category_ids if str(cat) not in reverse_map]
        if unknown:
            raise ValueError(f"--focus-classes에 데이터셋 class_map에 없는 원본 약 번호가 있습니다: {', '.join(map(str, unknown))}")
        focus_yolo_ids = {reverse_map[str(cat)] for cat in focus_category_ids}

    view = work / "yolo_data"
    oversampled_images = 0
    extra_copies = 0
    focused_class_hits = Counter()
    sharpen_jobs = []
    t_unsharp_start = perf_counter()

    for split in ("train", "val"):
        images, labels = root / "images" / split, root / "labels" / split
        photo_by_rel_stem = {}
        for photo in sorted(images.rglob("*")):
            if photo.is_file() and photo.suffix.lower() in IMAGE_EXTENSIONS:
                rel = photo.relative_to(images)
                dest = view / "images" / split / rel
                dest.parent.mkdir(parents=True, exist_ok=True)
                if unsharp["enabled"]:
                    sharpen_jobs.append((photo.resolve(), dest))
                else:
                    dest.symlink_to(photo.absolute())
                photo_by_rel_stem[rel.with_suffix("")] = (photo, rel, dest)
        for label in sorted(labels.rglob("*.txt")):
            rel_label = label.relative_to(labels)
            dest = view / "labels" / split / rel_label
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(label, dest)
            if split == "train" and focus_yolo_ids and focus_repeat > 1:
                boxes, _ = combined_boxes(label.read_bytes(), label, len(names))
                matched_cids = {box[0] for box in boxes if box[0] in focus_yolo_ids}
                if matched_cids:
                    key = rel_label.with_suffix("")
                    if key not in photo_by_rel_stem:
                        raise FileNotFoundError(f"오버샘플링 대상 라벨에 대응하는 사진을 찾지 못했습니다: {label}")
                    photo, rel_photo, rendered_dest = photo_by_rel_stem[key]
                    oversampled_images += 1
                    for cid in matched_cids:
                        focused_class_hits[names[cid]] += 1
                    for copy_idx in range(2, focus_repeat + 1):
                        dup_stem = f"{rel_photo.stem}__focusdup{copy_idx}"
                        dup_photo_dest = view / "images" / split / rel_photo.with_name(dup_stem + rel_photo.suffix)
                        dup_label_dest = view / "labels" / split / rel_label.with_name(dup_stem + ".txt")
                        target_photo = rendered_dest.absolute() if unsharp["enabled"] else photo.absolute()
                        dup_photo_dest.symlink_to(target_photo)
                        shutil.copyfile(label, dup_label_dest)
                        extra_copies += 1

    if unsharp["enabled"] and sharpen_jobs:
        workers = min(8, max(2, (os.cpu_count() or 4)))
        print(f"Unsharp Masking 전처리 생성 중 | radius={unsharp['radius']}, percent={unsharp['percent']}%, "
              f"threshold={unsharp['threshold']} | 총 {len(sharpen_jobs)}장 (원본 데이터셋 무변경)...", flush=True)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(lambda job: apply_unsharp_image_file(job[0], job[1], unsharp), sharpen_jobs))
        print(f"Unsharp Masking 전처리 완료 | {len(sharpen_jobs)}장 ({perf_counter() - t_unsharp_start:.1f}초)", flush=True)

    cfg = dict(path=str(view), train="images/train", val="images/val", names=names)
    path = view / "data.local.yaml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    focus_summary = dict(
        focus_enabled=bool(focus_yolo_ids and focus_repeat > 1),
        focus_category_ids=[int(c) for c in (focus_category_ids or [])],
        focus_repeat=int(focus_repeat),
        matched_train_images=oversampled_images,
        added_train_image_copies=extra_copies,
        effective_train_images=sum(1 for p in (view / "images" / "train").rglob("*") if (p.is_file() or p.is_symlink()) and p.suffix.lower() in IMAGE_EXTENSIONS),
        matched_train_images_per_category=dict(sorted(focused_class_hits.items(), key=lambda kv: int(kv[0]))),
    )
    return path, focus_summary


# 학습 입력 설정과 검증 채점

def save_json(path, value):
    from tempfile import NamedTemporaryFile
    path = Path(path)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                prefix=".json-", suffix=".tmp", delete=False) as file:
            temporary = Path(file.name)
            json.dump(value, file, ensure_ascii=False, indent=2, allow_nan=False)
            file.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


TIMING_COLUMNS = ("epoch", "train_seconds", "validation_seconds", "diagnostic_seconds",
                  "epoch_seconds", "elapsed_training_seconds")
# 전체 경계: on_train_epoch_start ~ on_fit_epoch_end.
# 학습 단계: on_train_epoch_start ~ on_train_epoch_end, 검증 단계: on_val_start ~ on_val_end.
TIMING_SCOPE = (
    "첫 에포크의 학습 시작부터 마지막으로 기록한 에포크의 검증·가중치 저장까지. "
    "학습 배치·에포크별 검증·가중치 저장·에포크 사이 처리를 포함한다. "
    "학습 준비, 학습 종료 후 best.pt 재평가, 제출 CSV, 보고서 생성은 제외한다. "
    "학습 단계와 검증 단계의 시간도 각각 기록하며, 나머지 처리는 에포크 전체 시간에 포함된다."
)


def format_duration(value):
    """초 단위 값을 사람이 읽을 시:분:초로 표시한다. 없는 기록은 0으로 만들지 않는다."""
    seconds = number(value)
    if seconds is None or seconds < 0:
        return "기록 없음"
    total = int(round(seconds))
    hours, rest = divmod(total, 3600)
    minutes, seconds = divmod(rest, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def read_timing(folder, metrics=None, notes=None):
    """두 모델의 공통 시간 기록을 읽는다. 이전 train_time_sec는 별도 값으로 보존한다."""
    folder = Path(folder)
    notes = [] if notes is None else notes
    metrics = metrics or {}
    fields = ("training_total_seconds", "epoch_seconds_mean", "epoch_seconds_min", "epoch_seconds_max",
              "train_seconds_total", "validation_seconds_total", "diagnostic_seconds_total")
    summary = dict.fromkeys(("timing_status", "epochs_completed", "timing_scope", *fields))
    legacy = number(metrics.get("train_time_sec"))
    summary["legacy_train_time_sec"] = legacy if legacy is not None and legacy >= 0 else None
    raw = {}
    path = folder / "timing.json"
    if path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(raw, dict) or raw.get("schema_version") != 1:
                raise ValueError("지원하지 않는 시간 기록 형식")
        except (OSError, ValueError) as error:
            notes.append(f"timing.json 읽기 실패 ({error})")
            raw = {}
    for key in fields:
        value = number(raw.get(key))
        if value is not None and value >= 0:
            summary[key] = value
    count = number(raw.get("epochs_completed"))
    if count is not None and count >= 0 and count.is_integer():
        summary["epochs_completed"] = int(count)
    if raw.get("status") in {"running", "completed"}:
        summary["timing_status"] = raw["status"]
    if isinstance(raw.get("timing_scope"), str):
        summary["timing_scope"] = raw["timing_scope"]

    rows = {}
    path = folder / "epoch_times.csv"
    columns = ("train_seconds", "validation_seconds", "diagnostic_seconds", "epoch_seconds",
               "elapsed_training_seconds")
    if path.is_file():
        try:
            with path.open(encoding="utf-8-sig", newline="") as file:
                reader = csv.DictReader(file)
                if not {"epoch", *columns}.issubset(reader.fieldnames or []):
                    raise ValueError("필수 시간 열 누락")
                for item in reader:
                    epoch = number(item.get("epoch"))
                    values = {key: number(item.get(key)) for key in columns}
                    if (epoch is None or not epoch.is_integer() or epoch < 1
                            or any(value is None or value < 0 for value in values.values())):
                        notes.append("epoch_times.csv의 불완전한 행 생략")
                        continue
                    rows[int(epoch)] = values
        except (OSError, ValueError, csv.Error) as error:
            notes.append(f"epoch_times.csv 읽기 실패 ({error})")
    rows = dict(sorted(rows.items()))
    if rows:
        durations = [row["epoch_seconds"] for row in rows.values()]
        total = rows[max(rows)]["elapsed_training_seconds"]
        # CSV 기록 직후 중단되어 JSON이 한 에포크 뒤처져도 완료된 행을 기준으로 표시한다.
        if (summary["epochs_completed"] != len(rows)
                or summary["training_total_seconds"] is None
                or not math.isclose(summary["training_total_seconds"], total, abs_tol=1e-6)):
            summary["timing_status"] = "running"
        summary.update(epochs_completed=len(rows), training_total_seconds=total,
                       epoch_seconds_mean=sum(durations) / len(durations),
                       epoch_seconds_min=min(durations), epoch_seconds_max=max(durations))
        for phase in ("train", "validation", "diagnostic"):
            summary[f"{phase}_seconds_total"] = sum(row[f"{phase}_seconds"] for row in rows.values())
        if summary["timing_scope"] is None:
            summary["timing_scope"] = (
                "첫 에포크 시작부터 마지막 기록 에포크 종료까지. 학습·검증·추가 진단·가중치 저장 포함; "
                "준비 및 학습 종료 후 재평가·제출·보고서 제외."
            )
    return summary, rows


class EpochTimer:
    """Ultralytics의 실제 에포크 경계에서 시간을 재고 매 에포크 기록을 보존한다."""

    def __init__(self, work, *, clock=None, synchronize=None):
        from time import perf_counter

        self.work = Path(work)
        self.clock = clock or perf_counter
        self.synchronize = synchronize or self._synchronize_device
        self.started = None
        self.active = None
        self.rows = {}
        self.status = "running"
        self.summary_printed = False

    @staticmethod
    def _synchronize_device(device):
        # GPU 연산은 비동기이므로 단계 경계에서만 기다린다. 배치마다 기다리지는 않는다.
        import torch

        kind = str(device).split(":", 1)[0]
        if kind == "cuda":
            torch.cuda.synchronize(device)
        elif kind == "mps":
            torch.mps.synchronize()

    def attach(self, model):
        for event in ("on_train_epoch_start", "on_train_epoch_end", "on_val_start", "on_val_end",
                      "on_fit_epoch_end", "on_train_end"):
            if event not in model.callbacks:
                raise RuntimeError(f"시간 측정에 필요한 Ultralytics callback이 없습니다: {event}")
            model.add_callback(event, getattr(self, event))

    def _now(self, context):
        self.synchronize(context.device)
        return self.clock()

    def on_train_epoch_start(self, trainer):
        now = self._now(trainer)
        epoch = int(trainer.epoch) + 1
        if self.started is None:
            self.started = now
        if self.active is None or self.active["epoch"] != epoch:
            self.active = dict(epoch=epoch, started=now, train_seconds=0.0, validation_seconds=0.0,
                               train_started=None, validation_started=None)
        else:
            # 메모리 부족 등의 자동 재시도도 같은 에포크에 든 시간으로 보존한다.
            self._close_phase("train", now)
            self._close_phase("validation", now)
        self.active["train_started"] = now

    def _close_phase(self, phase, now):
        started = self.active[f"{phase}_started"]
        if started is not None:
            self.active[f"{phase}_seconds"] += now - started
            self.active[f"{phase}_started"] = None

    def on_train_epoch_end(self, trainer):
        if self.active is not None and self.active["epoch"] == int(trainer.epoch) + 1:
            self._close_phase("train", self._now(trainer))

    def on_val_start(self, validator):
        # final_eval()도 검증 callback을 부르므로 학습 중 활성 에포크만 측정한다.
        if self.active is not None and getattr(validator, "training", False):
            self.active["validation_started"] = self._now(validator)

    def on_val_end(self, validator):
        if self.active is not None and self.active["validation_started"] is not None:
            self._close_phase("validation", self._now(validator))

    def on_fit_epoch_end(self, trainer):
        # 학습 종료 후 best.pt 재검증이 호출하는 같은 callback은 새 행을 만들지 않는다.
        if self.active is None or self.active["epoch"] != int(trainer.epoch) + 1:
            return
        now = self._now(trainer)
        self._close_phase("train", now)
        self._close_phase("validation", now)
        epoch = self.active["epoch"]
        row = dict(epoch=epoch, train_seconds=self.active["train_seconds"],
                   validation_seconds=self.active["validation_seconds"], diagnostic_seconds=0.0,
                   epoch_seconds=now - self.active["started"], elapsed_training_seconds=now - self.started)
        self.rows[epoch] = row
        self.active = None
        if bool(getattr(trainer, "stop", False)) or epoch >= int(trainer.epochs):
            self.status = "completed"
        self._save()
        print(f"에포크 시간 {epoch}/{trainer.epochs} | 학습 {row['train_seconds']:.1f}초 / "
              f"검증 {row['validation_seconds']:.1f}초 / 전체 {row['epoch_seconds']:.1f}초 | "
              f"누적 {format_duration(row['elapsed_training_seconds'])}", flush=True)
        if self.status == "completed":
            self._print_summary()

    def summary(self):
        rows = list(self.rows.values())
        durations = [row["epoch_seconds"] for row in rows]
        return dict(schema_version=1, status=self.status, epochs_completed=len(rows),
                    training_total_seconds=rows[-1]["elapsed_training_seconds"] if rows else 0.0,
                    epoch_seconds_mean=sum(durations) / len(durations) if durations else None,
                    epoch_seconds_min=min(durations) if durations else None,
                    epoch_seconds_max=max(durations) if durations else None,
                    train_seconds_total=sum(row["train_seconds"] for row in rows),
                    validation_seconds_total=sum(row["validation_seconds"] for row in rows),
                    diagnostic_seconds_total=0.0, timing_scope=TIMING_SCOPE)

    def _save(self):
        from tempfile import NamedTemporaryFile

        # 임시 파일을 완성한 뒤 교체해 중단 시 이전 정상 기록을 보존한다.
        for filename in ("epoch_times.csv", "timing.json"):
            temporary = None
            try:
                with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=self.work,
                                        prefix=".timing-", suffix=".tmp", delete=False) as file:
                    temporary = Path(file.name)
                    if filename.endswith(".csv"):
                        writer = csv.DictWriter(file, fieldnames=TIMING_COLUMNS)
                        writer.writeheader()
                        writer.writerows(self.rows.values())
                    else:
                        json.dump(self.summary(), file, ensure_ascii=False, indent=2, allow_nan=False)
                        file.write("\n")
                temporary.replace(self.work / filename)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)

    def _print_summary(self):
        if self.summary_printed or not self.rows:
            return
        summary = self.summary()
        print(f"학습 시간 합계 {format_duration(summary['training_total_seconds'])} "
              f"({summary['training_total_seconds']:.1f}초) | 완료 {summary['epochs_completed']}에포크 / "
              f"에포크 평균 {summary['epoch_seconds_mean']:.1f}초 "
              "(학습 준비·종료 후 재평가·제출·보고서 제외)", flush=True)
        self.summary_printed = True

    def on_train_end(self, trainer):
        self.finish()

    def finish(self):
        # final_eval() 이후에도 마지막 실제 에포크의 종료시각을 그대로 사용한다.
        self.status = "completed"
        self._save()
        self._print_summary()
        return self.summary()


# 동결 실험: Ultralytics의 기본 freeze를 이용하고 실제 Trainer 상태를 확인한다.
# 사용자 동결과 프레임워크가 자체적으로 고정하는 파라미터(예: DFL)를 구분한다.
FREEZE_FIELDS = (
    "freeze_mode", "freeze_requested", "freeze_requested_blocks", "freeze_unfreeze_after",
    "freeze_unfreeze_epoch", "freeze_status", "freeze_total_parameters",
    "freeze_initial_trainable_parameters", "freeze_initial_frozen_parameters", "freeze_initial_trainable_pct",
    "freeze_initial_user_frozen_parameters", "freeze_initial_other_frozen_parameters",
    "freeze_final_trainable_parameters", "freeze_final_frozen_parameters", "freeze_final_trainable_pct",
    "freeze_best_trainable_parameters", "freeze_best_frozen_parameters", "freeze_best_trainable_pct",
    "cuda_train_peak_allocated_mib", "cuda_train_peak_reserved_mib",
)
FREEZE_EPOCH_COLUMNS = (
    "epoch", "stage", "active_user_freeze_blocks", "total_parameters", "trainable_parameters",
    "frozen_parameters", "trainable_pct", "user_frozen_parameters", "other_frozen_parameters",
    "selected_batchnorm_count", "selected_batchnorm_eval_count", "cuda_train_peak_allocated_mib",
    "cuda_train_peak_reserved_mib",
)


def freeze_argument(value):
    """N=앞 N개; 쉼표 목록=명시한 블록 인덱스. 단일 인덱스는 --freeze-layers 사용."""
    try:
        values = [int(part.strip()) for part in value.split(",")]
        if any(index < 0 for index in values) or len(set(values)) != len(values):
            raise ValueError
    except ValueError as error:
        raise argparse.ArgumentTypeError("--freeze는 0 이상의 개수 N 또는 중복 없는 인덱스 목록(예: 0,3,5)입니다.") from error
    return sorted(values) if "," in value else values[0]


def detection_blocks(network):
    """YOLO의 실제 최상위 model.<index> 블록. 내부 Conv/BN 개수와 혼동하지 않는다."""
    import torch
    # 단일 장치가 기본이지만 래핑된 모델도 인덱스 확인 시 벗겨 낸다.
    while isinstance(network, (torch.nn.DataParallel, torch.nn.parallel.DistributedDataParallel)) or hasattr(network, "_orig_mod"):
        network = network._orig_mod if hasattr(network, "_orig_mod") else network.module
    blocks = getattr(network, "model", None)
    if not isinstance(blocks, (torch.nn.Sequential, torch.nn.ModuleList)) or not len(blocks):
        raise ValueError("모델의 최상위 YOLO 블록(model.0, model.1, ...) 구조를 확인할 수 없습니다.")
    return blocks


def requested_freeze_indices(network, requested):
    blocks = detection_blocks(network)
    if isinstance(requested, int) and not 0 <= requested <= len(blocks):
        raise ValueError(f"--freeze는 이 모델에서 0~{len(blocks)} 범위여야 합니다: {requested}")
    indices = list(range(requested)) if isinstance(requested, int) else sorted(requested)
    if any(index < 0 or index >= len(blocks) for index in indices) or len(set(indices)) != len(indices):
        raise ValueError(f"동결 블록 인덱스는 0~{len(blocks)-1}만 가능합니다: {indices}")
    selected = set(indices)
    if selected and not any(p.numel() for i in selected for p in blocks[i].parameters()):
        raise ValueError("선택한 블록에는 가중치가 없습니다. --list-layers로 확인하세요.")
    if selected and not any(p.numel() for i, block in enumerate(blocks) if i not in selected for p in block.parameters()):
        raise ValueError("모든 가중치 블록을 동결할 수 없습니다. 학습할 블록을 남겨 주세요.")
    return indices


def block_inventory(network):
    result = []
    for index, block in enumerate(detection_blocks(network)):
        params = list(block.parameters())
        result.append(dict(index=index, module=type(block).__name__, total_parameters=sum(p.numel() for p in params),
                           trainable_parameters=sum(p.numel() for p in params if p.requires_grad),
                           frozen_parameters=sum(p.numel() for p in params if not p.requires_grad)))
    return result


def list_model_layers(args):
    """데이터셋 없이 가중치를 읽어 블록 번호와 크기만 조사한다 (학습하지 않음)."""
    from ultralytics import YOLO

    weights = args.weights.expanduser().resolve() if args.weights else (args.model or "yolo26m") + ".pt"
    if args.weights and (not weights.is_file() or weights.suffix.lower() != ".pt"):
        raise ValueError("--weights에는 실제 검출 가중치 .pt 파일을 지정하세요.")
    model = YOLO(str(weights))
    if model.task != "detect":
        raise ValueError("객체 검출 가중치가 필요합니다.")
    layers = block_inventory(model.model)
    selected = set(requested_freeze_indices(model.model, args.freeze))
    backbone = getattr(model.model, "yaml", {}).get("backbone", [])
    print(f"모델: {weights} | 최상위 블록 {len(layers)}개 | 입력 가중치 기준 파라미터 수")
    print("번호  영역            모듈                     파라미터     요청 동결")
    for row in layers:
        i = row["index"]
        region = "Backbone" if i < len(backbone) else "Head/Neck" if backbone else "미확인"
        print(f"{i:>4}  {region:<15} {row['module']:<22} {row['total_parameters']:>12,}     {'YES' if i in selected else '-'}")
    print("클래스 수에 따라 실제 학습 모델의 파라미터 수가 달라질 수 있습니다. 실제 동결은 학습 후 freeze_summary.json 확인.")


def freeze_metadata(config, metrics, folder=None, notes=None):
    """새 실험의 동결 기록만 읽는다. 이전 실행의 미기록을 freeze=0으로 추정하지 않는다."""
    summary = {}
    if folder is not None and (folder / "freeze_summary.json").is_file():
        summary = read_json(folder / "freeze_summary.json", notes if notes is not None else [])
    return {key: metrics.get(key, summary.get(key, config.get(key))) for key in FREEZE_FIELDS}


class FreezeTracker:
    """Trainer가 구성한 실제 모델에서 requires_grad/optimizer/BN 상태를 검증하고 기록.

    동결 해제는 같은 train()의 에포크 시작에서 수행한다. optimizer/scheduler를 재생성하지 않으며
    자체 고정 대상은 그대로 둔다. CUDA 메모리는 학습 단계의 allocator peak만 기록한다.
    """

    def __init__(self, work, requested, indices, unfreeze_after):
        self.work = Path(work)
        self.requested = requested
        self.indices = list(indices)
        self.unfreeze_after = unfreeze_after
        self.mode = "scheduled" if unfreeze_after is not None else "fixed" if indices else "none"
        self.patterns = tuple(f"model.{i}." for i in indices)
        self.protected = ()
        self.user_names = set()
        self.initial = None
        self.initial_blocks = []
        self.final_blocks = []
        self.rows = {}
        self.active = None
        self.unfreeze_epoch = None
        self.best_epoch = None
        self.status = "planned"

    def plan(self):
        return dict(freeze=self.requested, freeze_mode=self.mode,
                    freeze_requested=str(self.requested), freeze_requested_blocks=",".join(map(str, self.indices)),
                    freeze_unfreeze_after=self.unfreeze_after, freeze_status="planned")

    def attach(self, model):
        for event in ("on_train_start", "on_train_epoch_start", "on_train_batch_start",
                      "on_train_epoch_end", "on_fit_epoch_end"):
            if event not in model.callbacks:
                raise RuntimeError(f"동결 검증에 필요한 Ultralytics callback이 없습니다: {event}")
            model.add_callback(event, getattr(self, event))

    def _optimizer_ids(self, trainer):
        return {id(p) for group in trainer.optimizer.param_groups for p in group["params"]}

    def _state(self, trainer, active_indices):
        params = dict(trainer.model.named_parameters())
        if not self.user_names.issubset(params):
            raise RuntimeError("학습 중 파라미터 이름 구조가 변경되어 동결 검증을 계속할 수 없습니다.")
        active = bool(active_indices)
        protected_enabled = [name for name, param in params.items()
                             if param.requires_grad and any(pattern in name for pattern in self.protected)]
        if protected_enabled:
            raise RuntimeError(f"프레임워크 자체 동결 파라미터가 해제되었습니다: {protected_enabled[:5]}")
        incorrect = [name for name in self.user_names if params[name].requires_grad == active]
        if incorrect:
            raise RuntimeError(f"요청한 동결/해제 상태와 실제 requires_grad가 다릅니다: {incorrect[:5]}")
        optimizer_ids = self._optimizer_ids(trainer)
        missing = [name for name, p in params.items() if p.requires_grad and id(p) not in optimizer_ids]
        if missing:
            raise RuntimeError(f"학습 가능 파라미터가 optimizer에 없습니다: {missing[:5]}")
        total = sum(p.numel() for p in params.values())
        trainable = sum(p.numel() for p in params.values() if p.requires_grad)
        if not trainable:
            raise RuntimeError("동결 후 학습 가능한 파라미터가 없습니다.")
        user_frozen = sum(params[name].numel() for name in self.user_names if not params[name].requires_grad)
        return dict(total_parameters=total, trainable_parameters=trainable, frozen_parameters=total-trainable,
                    trainable_pct=100.0*trainable/total, user_frozen_parameters=user_frozen,
                    other_frozen_parameters=total-trainable-user_frozen)

    def on_train_start(self, trainer):
        # 실제 Trainer가 대상 클래스 수로 헤드를 만든 뒤, optimizer까지 준비한 상태이다.
        if self.unfreeze_after is not None and (getattr(trainer, "world_size", 1) > 1 or getattr(trainer.args, "compile", False)):
            raise RuntimeError("자동 동결 해제는 단일 장치의 비컴파일 학습에서만 지원합니다.")
        actual_indices = requested_freeze_indices(trainer.model, self.requested)
        if actual_indices != self.indices:
            raise RuntimeError("입력 모델과 실제 학습 모델의 동결 블록이 다릅니다.")
        native = tuple(getattr(trainer, "freeze_layer_names", ()))
        if self.indices and not set(self.patterns).issubset(native):
            raise RuntimeError("Ultralytics Trainer가 요청한 freeze 블록을 적용하지 않았습니다. 버전을 확인하세요.")
        self.protected = tuple(pattern for pattern in native if pattern not in self.patterns)
        # 영구 동결(DFL/teacher 등)이나 비부동소수점 파라미터는 해제 대상이 아니다.
        params = dict(trainer.model.named_parameters())
        self.user_names = {name for name, p in params.items()
                           if any(pattern in name for pattern in self.patterns)
                           and not any(pattern in name for pattern in self.protected)
                           and p.is_floating_point()}
        if self.indices and not self.user_names:
            raise RuntimeError("실제로 동결할 사용자 파라미터가 없습니다.")
        if self.unfreeze_after is not None:
            ids = self._optimizer_ids(trainer)
            missing = [name for name in self.user_names if id(params[name]) not in ids]
            if missing:
                raise RuntimeError("이 Ultralytics 버전은 동결 파라미터를 optimizer에서 제외합니다. 자동 해제를 안전하게 수행할 수 없습니다.")
        self.initial = self._state(trainer, self.indices)
        self.initial_blocks = block_inventory(trainer.model)
        self.final_blocks = self.initial_blocks
        self.status = "running"
        self._save_summary()
        print(f"동결 초기 상태 | 요청 {self.requested} | 학습 가능 {self.initial['trainable_parameters']:,} / "
              f"전체 {self.initial['total_parameters']:,} ({self.initial['trainable_pct']:.2f}%) | "
              f"사용자 동결 {self.initial['user_frozen_parameters']:,} / 기타 동결 {self.initial['other_frozen_parameters']:,}", flush=True)

    def _memory(self, trainer):
        import torch
        if str(trainer.device).split(":", 1)[0] != "cuda":
            return None, None
        return (torch.cuda.max_memory_allocated(trainer.device) / 2**20,
                torch.cuda.max_memory_reserved(trainer.device) / 2**20)

    def on_train_epoch_start(self, trainer):
        import torch
        epoch = int(trainer.epoch) + 1
        release = self.unfreeze_after is not None and epoch > self.unfreeze_after
        indices = [] if release else self.indices
        if release:
            native = getattr(trainer, "freeze_layer_names", None)
            if not isinstance(native, (list, tuple)):
                raise RuntimeError("동결 해제에 필요한 Trainer freeze_layer_names가 없습니다.")
            # 공식 Trainer와 동일한 패턴을 제거해야 BN 통계도 다시 학습된다.
            for name, param in trainer.model.named_parameters():
                if name in self.user_names:
                    param.requires_grad_(True)
            trainer.freeze_layer_names = [pattern for pattern in native if pattern not in self.patterns]
        state = self._state(trainer, indices)
        stage = "unfrozen" if release else "frozen" if indices else "none"
        if release and self.unfreeze_epoch is None:
            self.unfreeze_epoch = epoch
            print(f"동결 해제 | epoch {epoch} | 학습 가능 {state['trainable_parameters']:,}개 | optimizer·scheduler 유지", flush=True)
        # 동일 에포크 재시도는 학습 단계 peak의 최댓값을 보존 (검증 peak는 제외).
        prior = (None, None)
        if self.active is not None and self.active["epoch"] == epoch:
            prior = self.active["peak"] if self.active["train_ended"] else self._memory(trainer)
            prior = tuple(max((x for x in pair if x is not None), default=None)
                          for pair in zip(prior, self.active["peak"]))
        if str(trainer.device).split(":", 1)[0] == "cuda":
            torch.cuda.reset_peak_memory_stats(trainer.device)
        row = dict(epoch=epoch, stage=stage, active_user_freeze_blocks=",".join(map(str, indices)), **state,
                   selected_batchnorm_count=None, selected_batchnorm_eval_count=None,
                   cuda_train_peak_allocated_mib=None, cuda_train_peak_reserved_mib=None)
        self.active = dict(epoch=epoch, row=row, checked=False, train_ended=False, peak=prior)

    def on_train_batch_start(self, trainer):
        # _model_train() 실행 이후 첫 배치에서 BN 모드 확인. 매 배치 검사하지 않는다.
        if self.active is None or self.active["checked"]:
            return
        import torch
        row = self.active["row"]
        selected = [module for name, module in trainer.model.named_modules()
                    if isinstance(module, torch.nn.BatchNorm2d) and any(p in name for p in self.patterns)
                    and not any(p in name for p in self.protected)]
        eval_count = sum(not module.training for module in selected)
        if (row["stage"] == "frozen" and eval_count != len(selected)) or (row["stage"] == "unfrozen" and eval_count):
            raise RuntimeError("동결/해제된 블록의 BatchNorm 학습 모드가 예상과 다릅니다.")
        row.update(selected_batchnorm_count=len(selected), selected_batchnorm_eval_count=eval_count)
        self.active["checked"] = True

    def on_train_epoch_end(self, trainer):
        if self.active is None or self.active["epoch"] != int(trainer.epoch) + 1:
            return
        if not self.active["checked"]:
            raise RuntimeError("실제 학습 배치에서 동결 상태를 확인하지 못했습니다.")
        row = self.active["row"]
        state = self._state(trainer, self.indices if row["stage"] == "frozen" else [])
        if any(row[key] != value for key, value in state.items()):
            raise RuntimeError("에포크 내부에서 동결 상태가 변경되었습니다.")
        peak = tuple(max((x for x in pair if x is not None), default=None)
                     for pair in zip(self.active["peak"], self._memory(trainer)))
        self.active.update(peak=peak, train_ended=True)
        row.update(cuda_train_peak_allocated_mib=peak[0], cuda_train_peak_reserved_mib=peak[1])
        self.final_blocks = block_inventory(trainer.model)

    def on_fit_epoch_end(self, trainer):
        # 최종 best.pt 검증의 중복 callback은 무시. 완료된 에포크만 기록한다.
        if self.active is None or self.active["epoch"] != int(trainer.epoch) + 1:
            return
        if not self.active["train_ended"]:
            raise RuntimeError("학습 종료 동결 검증이 누락되었습니다.")
        row = self.active["row"]
        self.rows[row["epoch"]] = row
        self.active = None
        self._save_epochs()
        self._save_summary()

    def metadata(self):
        flat = {key: None for key in FREEZE_FIELDS}
        flat.update({key: value for key, value in self.plan().items() if key in flat})
        flat["freeze_status"] = self.status
        flat["freeze_unfreeze_epoch"] = next((ep for ep, row in self.rows.items() if row["stage"] == "unfrozen"), None)
        initial = self.initial or {}
        last = self.rows[max(self.rows)] if self.rows else {}
        best = self.rows.get(self.best_epoch, {})
        flat["freeze_total_parameters"] = initial.get("total_parameters")
        for prefix, row in (("initial", initial), ("final", last), ("best", best)):
            for key in ("trainable_parameters", "frozen_parameters", "trainable_pct"):
                flat[f"freeze_{prefix}_{key}"] = row.get(key)
        for key in ("user_frozen_parameters", "other_frozen_parameters"):
            flat[f"freeze_initial_{key}"] = initial.get(key)
        for key in ("cuda_train_peak_allocated_mib", "cuda_train_peak_reserved_mib"):
            flat[key] = max((row[key] for row in self.rows.values() if row[key] is not None), default=None)
        return flat

    def _save_epochs(self):
        from tempfile import NamedTemporaryFile
        temp = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8-sig", newline="", dir=self.work,
                                    prefix=".freeze-", suffix=".tmp", delete=False) as file:
                temp = Path(file.name)
                writer = csv.DictWriter(file, fieldnames=FREEZE_EPOCH_COLUMNS)
                writer.writeheader()
                writer.writerows(self.rows.values())
            temp.replace(self.work / "freeze_epochs.csv")
        finally:
            if temp is not None:
                temp.unlink(missing_ok=True)

    def _save_summary(self):
        summary = dict(schema_version=1, **self.metadata(), requested_block_indices=self.indices,
                       initial_blocks=self.initial_blocks, final_blocks=self.final_blocks if self.rows else [],
                       epochs_recorded=len(self.rows), best_epoch=self.best_epoch,
                       permanent_patterns=list(self.protected),
                       verification="실제 Trainer requires_grad, optimizer 등록, 첫 배치 BatchNorm 모드 확인; 가중치 값 자체의 전후 비교는 아님.",
                       cuda_memory_scope="CUDA 학습 에포크 시작~학습 종료의 PyTorch allocator peak (MiB). 검증·추론·준비 제외; 다른 프로세스/전체 GPU 사용량 아님.")
        save_json(self.work / "freeze_summary.json", summary)

    def finish(self, best_epoch, epochs_completed):
        # 학습 자체가 성공했다면 기록 누락만으로 기존 best 평가/제출을 막지 않는다.
        complete = self.initial is not None and bool(self.rows) and set(self.rows) == set(range(1, epochs_completed+1))
        self.best_epoch = best_epoch
        self.status = "completed" if complete else "incomplete"
        if not complete:
            print("주의: 실제 학습 에포크와 동결 검증 기록 불일치. 동결 기록 상태 incomplete; 기존 평가·제출은 계속합니다.",
                  file=sys.stderr, flush=True)
        self._save_summary()
        # geometry callback이 기록한 실제 입력 shape 등 기존 config 필드는 보존한다.
        path = self.work / "config.json"
        config = json.loads(path.read_text(encoding="utf-8"))
        config.update(self.metadata())
        save_json(path, config)
        if self.mode == "scheduled" and self.metadata()["freeze_unfreeze_epoch"] is None:
            print("주의: 동결 해제 예정 에포크 전에 학습이 종료되었습니다. 실제 해제 기록 없음.", flush=True)
        return self.metadata()


def read_freeze_history(folder, notes):
    """동결 기록의 실제 완료 에포크를 보고서에 연결한다. 구버전은 빈 기록으로 유지."""
    path = folder / "freeze_epochs.csv"
    if not path.is_file():
        return {}
    rows = {}
    try:
        with path.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            required = {"epoch", "trainable_pct", "cuda_train_peak_allocated_mib", "cuda_train_peak_reserved_mib"}
            if not required.issubset(reader.fieldnames or []):
                raise ValueError("동결 기록 필수 열 누락")
            for row in reader:
                ep, pct = number(row["epoch"]), number(row["trainable_pct"])
                if ep is None or not ep.is_integer() or ep < 1 or pct is None or not 0 <= pct <= 100:
                    notes.append("freeze_epochs.csv의 잘못된 행 생략")
                    continue
                values = dict(freeze_trainable_pct=pct, freeze_frozen_pct=100-pct)
                for key in ("cuda_train_peak_allocated_mib", "cuda_train_peak_reserved_mib"):
                    value = number(row.get(key))
                    if value is not None and value >= 0:
                        values[key] = value
                rows[int(ep)] = values
    except (OSError, ValueError, csv.Error) as error:
        notes.append(f"freeze_epochs.csv 읽기 실패 ({error})")
    return dict(sorted(rows.items()))


def parse_model_name(value):
    name = value.strip().lower().removesuffix(".pt")
    if name not in DETECTION_MODELS:
        raise argparse.ArgumentTypeError(f"지원하는 모델 이름을 지정하세요. {', '.join(DETECTION_MODELS)}")
    return name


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


def image_size_argument(value):
    """CLI에서는 양의 긴 변 또는 original을 받는다. 모델에는 항상 정수 한 개를 넘긴다."""
    if value.lower() == "original":
        return "original"
    try:
        side = int(value)
    except ValueError:
        side = 0
    if side < 1:
        raise argparse.ArgumentTypeError("--image-size에는 양의 정수 또는 original을 지정하세요.")
    return side


# 원본 기본값/기하 증강 preset/사용자 개별 override를 한 곳에서 합성한다.
# copy_paste는 기존 preset 호환을 위해 목록에는 유지하되 bbox 전용 학습에서 양수 요청은 막는다.
GEOMETRY_AUGMENT_KEYS = ("scale", "translate", "degrees", "shear", "perspective", "fliplr", "flipud",
                         "mosaic", "mixup", "cutmix", "copy_paste")
MIX_AUGMENT_KEYS = ("mosaic", "mixup", "cutmix", "copy_paste")
AUGMENTATION_FLOAT_OPTIONS = {
    "scale": (1.0, "확대/축소 강도 (0.1이면 약 0.9~1.1배)"),
    "translate": (1.0, "이미지 이동 강도 (이미지 크기에 대한 비율)"),
    "degrees": (180.0, "무작위 회전 최대 각도(도)"),
    "shear": (180.0, "무작위 기울임 최대 각도(도)"),
    "perspective": (0.001, "원근 변형 강도"),
    "fliplr": (1.0, "좌우 반전 확률"),
    "flipud": (1.0, "상하 반전 확률"),
    "mosaic": (1.0, "Mosaic 적용 확률"),
    "mixup": (1.0, "MixUp 적용 확률"),
    "cutmix": (1.0, "CutMix 적용 확률"),
    "copy_paste": (1.0, "CopyPaste 강도 (이 bbox 전용 프로그램에서는 0만 허용)"),
    "hsv_h": (1.0, "색조 변화 강도"),
    "hsv_s": (1.0, "채도 변화 강도"),
    "hsv_v": (1.0, "명도 변화 강도"),
    "bgr": (1.0, "RGB/BGR 채널 교환 확률"),
    "multi_scale": (1.0, "배치 입력 크기 변화 강도 (1 미만, 원본 크기 실험은 0 권장)"),
}
AUGMENTATION_SETTING_KEYS = (*AUGMENTATION_FLOAT_OPTIONS, "close_mosaic", "rect")
AUGMENTATION_FIELDS = ("augmentation_mode", *(f"aug_{key}" for key in AUGMENTATION_SETTING_KEYS),
                       "aug_albumentations_mode", "aug_plots", "aug_mosaic_off_after_requested",
                       "aug_mix_close_planned_epoch", "aug_mix_close_observed_epoch", "aug_mix_close_status")


def augmentation_float_argument(key, value):
    maximum = AUGMENTATION_FLOAT_OPTIONS[key][0]
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError(f"--{key.replace('_', '-')}에는 숫자가 필요합니다.") from error
    if not math.isfinite(result) or not 0 <= result <= maximum or (key == "multi_scale" and result >= 1):
        bound = f"0 이상 {maximum:g} {'미만' if key == 'multi_scale' else '이하'}"
        raise argparse.ArgumentTypeError(f"--{key.replace('_', '-')}는 유한한 {bound} 값이어야 합니다.")
    if key == "copy_paste" and result > 0:
        raise argparse.ArgumentTypeError("현재 데이터는 bbox 5열 TXT만 지원합니다. CopyPaste에는 polygon 라벨이 필요하므로 --copy-paste 0만 가능합니다.")
    return result


def augmentation_overrides(args):
    """None(미지정)과 명시적인 0(OFF)을 구별한다. 별도 preset을 암묵적으로 활성화하지 않는다."""
    return {key: getattr(args, key) for key in AUGMENTATION_FLOAT_OPTIONS if getattr(args, key, None) is not None}


def add_image_size_options(parser, default):
    parser.add_argument("--image-size", "--size", type=image_size_argument, default=default, metavar="N|original",
                        help="입력 긴 변. original은 원본 긴 변을 읽음 (기본 직사각형·기하 증강 제한)")
    geometry = parser.add_mutually_exclusive_group()
    geometry.add_argument("--rect", action="store_true", help="직사각형 학습 (original 기본; 혼합 증강 양수와 충돌)")
    geometry.add_argument("--square", action="store_true", help="정사각형 학습만 사용. original의 기존 기하 증강 제한은 유지")
    geometry.add_argument("--geometry-augment", action="store_true",
                          help="YOLO 기본 기하 증강 사용 (rect=False, 기본 입력 크기 고정, 개별 옵션으로 덮어쓰기 가능)")
    group = parser.add_argument_group("개별 이미지 증강 (미지정=기존 동작, 0=OFF)")
    for key, (_, description) in AUGMENTATION_FLOAT_OPTIONS.items():
        name = "--" + key.replace("_", "-")
        group.add_argument(name, dest=key, type=lambda value, k=key: augmentation_float_argument(k, value),
                           default=None, metavar="VALUE", help=description)
    close = group.add_mutually_exclusive_group()
    close.add_argument("--close-mosaic", type=int, metavar="N",
                       help="Ultralytics 방식: 예정된 마지막 N에폭에서 혼합 증강 종료 (0=종료 기능 OFF)")
    close.add_argument("--mosaic-off-after", type=int, metavar="N",
                       help="처음 N에폭 후 혼합 증강 종료 (N+1번째 시작부터 OFF, patience와 독립)")
    group.add_argument("--no-albumentations", action="store_true",
                       help="선택적 Albumentations 기본/사용자 변환 제외 (지원 버전에서 augmentations=[])")
    group.add_argument("--plots", action="store_true", help="증강된 학습 배치 등 Ultralytics 그림 저장 (기본 OFF)")


def validate_augmentation_options(args):
    overrides = augmentation_overrides(args)
    mixing = [key for key in MIX_AUGMENT_KEYS if overrides.get(key, 0) > 0]
    if getattr(args, "rect", False) and mixing:
        raise ValueError(f"--rect에서는 {', '.join(mixing)} 혼합 증강이 비활성화됩니다. --square를 사용하거나 --rect를 빼세요.")
    close = getattr(args, "close_mosaic", None)
    after = getattr(args, "mosaic_off_after", None)
    if close is not None and not 0 <= close <= args.epochs:
        raise ValueError("--close-mosaic는 0 이상 --epochs 이하의 정수여야 합니다.")
    if after is not None and not 1 <= after < args.epochs:
        raise ValueError("--mosaic-off-after는 1 이상 --epochs 미만의 정수여야 합니다. 처음부터 끄려면 --mosaic 0을 사용하세요.")
    if close is not None and after is not None:
        raise ValueError("--close-mosaic와 --mosaic-off-after를 동시에 사용할 수 없습니다.")


def resolve_image_size(args, dimensions):
    args.image_size_mode = "original" if args.image_size == "original" else "numeric"
    if args.image_size_mode == "numeric":
        return
    sizes = sorted(set(dimensions))
    long_sides = {max(size) for size in sizes}
    if len(long_sides) != 1:
        raise ValueError(f"원본 긴 변이 하나여야 한 imgsz에서 모든 사진의 배율을 유지할 수 있습니다: {sizes}. "
                         "크기를 조절하려면 숫자 --image-size 1280 --rect처럼 긴 변을 지정하세요.")
    args.image_size = long_sides.pop()
    args.original_sizes_wh = [list(size) for size in sizes]
    # 혼합 증강만 켜면 필요한 정사각형 입력으로 바꾼다. 그 외 증강은 직사각형에서도 독립 지정 가능.
    mixing = any(augmentation_overrides(args).get(key, 0) > 0 for key in MIX_AUGMENT_KEYS)
    args.rect = not (getattr(args, "geometry_augment", False) or getattr(args, "square", False) or mixing)
    print(f"원본 해상도 모드 | 원본 가로×세로 {sizes} | imgsz={args.image_size}, rect={args.rect}", flush=True)


def augmentation_metadata(config):
    """기록된 값만 비교표에 사용한다. 구버전의 미기록 값을 기본값으로 추정하지 않는다."""
    actual = config.get("training_augmentation_initial") or {}
    schedule = config.get("augmentation_schedule") or {}
    if not isinstance(actual, dict):
        actual = {}
    if not isinstance(schedule, dict):
        schedule = {}
    result = dict.fromkeys(AUGMENTATION_FIELDS)
    result.update({f"aug_{key}": actual[key] for key in AUGMENTATION_SETTING_KEYS if key in actual})
    result.update(augmentation_mode=config.get("augmentation_mode"),
                  aug_albumentations_mode=config.get("albumentations_mode"), aug_plots=config.get("plots"),
                  aug_mosaic_off_after_requested=config.get("mosaic_off_after_requested"),
                  aug_mix_close_planned_epoch=schedule.get("planned_off_epoch"),
                  aug_mix_close_observed_epoch=schedule.get("observed_off_epoch"),
                  aug_mix_close_status=schedule.get("status"))
    return result


def mix_transform_probabilities(dataset):
    """실제 main-process dataset의 변환 트리에서 혼합 증강 p를 읽는다 (임의로 변환하지 않음)."""
    names = {"Mosaic": "mosaic", "MixUp": "mixup", "CutMix": "cutmix", "CopyPaste": "copy_paste"}
    observed, seen = {}, set()
    def visit(node):
        if node is None or id(node) in seen:
            return
        seen.add(id(node))
        if isinstance(node, (list, tuple)):
            for child in node:
                visit(child)
            return
        key = names.get(type(node).__name__)
        if key is not None:
            value = number(getattr(node, "p", None))
            if value is not None and 0 <= value <= 1:
                observed.setdefault(key, []).append(value)
        # Compose와 혼합 변환 내부의 pre_transform도 확인한다.
        for attr in ("transforms", "pre_transform"):
            child = getattr(node, attr, None)
            if child is not None:
                visit(child)
    visit(getattr(dataset, "transforms", None))
    return {key: max(values) for key, values in observed.items()}


def apply_training_geometry(args, model, options, work):
    """기존 학습 모드의 전달값 보존 → 개별 옵션 우선 → 실제 설정/종료 관측 기록."""
    geometry_augment = getattr(args, "geometry_augment", False)
    original = getattr(args, "image_size_mode", None) == "original"
    square = getattr(args, "square", False)
    rect = getattr(args, "rect", False)
    overrides = augmentation_overrides(args)
    after = getattr(args, "mosaic_off_after", None)
    close = getattr(args, "close_mosaic", None)
    no_albumentations = getattr(args, "no_albumentations", False)
    custom = bool(overrides or after is not None or close is not None or no_albumentations)
    validate_augmentation_options(args)
    if original or rect or square or geometry_augment or custom:
        options["rect"] = rect and not geometry_augment and not square
    if original:
        # 기존 original과 동일한 stride 제한. 새 square도 같은 기준을 따른다.
        stride = max(32, int(model.model.stride.max()))
        if args.image_size % stride:
            raise ValueError(f"원본 긴 변 {args.image_size}px을 이 모델은 {stride}px 단위로 올림합니다. "
                             "리사이즈를 허용하려면 숫자 --image-size를 사용하세요.")
        if not geometry_augment:
            options.update({key: 0.0 for key in GEOMETRY_AUGMENT_KEYS})
            options["multi_scale"] = 0.0
    if geometry_augment or custom:
        from ultralytics.cfg import DEFAULT_CFG
        if geometry_augment:
            # 기존 preset의 동작은 그대로 유지. 개별 지정이 없으면 설치된 기본 기하 설정 사용.
            options.update({key: getattr(DEFAULT_CFG, key) for key in (*GEOMETRY_AUGMENT_KEYS, "close_mosaic")
                            if hasattr(DEFAULT_CFG, key)})
            options["multi_scale"] = 0.0
        requested = dict(overrides)
        if after is not None:
            requested["close_mosaic"] = args.epochs - after
        elif close is not None:
            requested["close_mosaic"] = close
        if no_albumentations:
            requested["augmentations"] = []
        missing = [key for key in requested if not hasattr(DEFAULT_CFG, key)]
        if missing:
            raise ValueError(f"설치된 Ultralytics에서 증강 설정을 확인할 수 없습니다: {', '.join(missing)}. 버전을 확인하세요 (자동 설치/변경 없음).")
        options.update(requested)
    if options.get("rect") is True and any(options.get(key, 0) > 0 for key in MIX_AUGMENT_KEYS):
        raise ValueError("직사각형 입력에서는 명시적으로 요청한 혼합 증강을 사용할 수 없습니다.")
    if original and overrides.get("multi_scale", 0) > 0:
        print("주의: --multi-scale이 0보다 커서 원본 긴 변은 기준 크기일 뿐 실제 모델 입력은 학습 중 변합니다.", flush=True)

    config_path = work / "config.json"
    def update_config(**values):
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config.update(values)
        save_json(config_path, config)

    mode = ("custom_over_geometry_default" if geometry_augment else "custom") if custom else (
        "geometry_default" if geometry_augment else "original_limited" if original else "framework_default")
    update_config(augmentation_mode=mode, augmentation_overrides=overrides,
                  square_requested=square, mosaic_off_after_requested=after, close_mosaic_requested=close,
                  no_albumentations_requested=no_albumentations, plots=bool(getattr(args, "plots", False)))
    schedule = {}
    active_mix = set()
    last_batch_epoch = 0
    checked_epoch = None

    def record_batch_shapes(trainer):
        dataset = trainer.train_loader.dataset
        actual_rect = bool(dataset.rect)
        if "rect" in options and actual_rect != bool(options["rect"]):
            raise RuntimeError("YOLO 학습 데이터셋에 요청한 입력 형태(rect)가 적용되지 않았습니다.")
        if (geometry_augment or custom) and not getattr(dataset, "augment", False):
            raise RuntimeError("YOLO 학습 데이터셋의 증강 경로가 비활성화되어 있습니다.")
        if actual_rect:
            shapes = sorted({(int(w), int(h)) for h, w in dataset.batch_shapes})
            shape_source = "rect_dataset_batch_shapes"
        else:
            side = int(dataset.imgsz)
            shapes = [(side, side)]
            shape_source = "square_dataset_imgsz"
        actual = {key: getattr(trainer.args, key) for key in AUGMENTATION_SETTING_KEYS if hasattr(trainer.args, key)}
        actual["rect"] = actual_rect
        # Trainer 인자와 실제 rect 제약을 구분한다. 혼합 증강은 rect에서 강제 OFF.
        if actual_rect:
            for key in ("mosaic", "mixup", "cutmix"):
                if key in actual:
                    actual[key] = 0.0
        for key, requested in overrides.items():
            if key not in actual or not math.isclose(float(actual[key]), requested, rel_tol=1e-7, abs_tol=1e-9):
                raise RuntimeError(f"요청한 증강 {key}={requested}와 Trainer 초기 설정 {actual.get(key)}이 다릅니다.")
        if (after is not None or close is not None) and actual.get("close_mosaic") != options.get("close_mosaic"):
            raise RuntimeError("요청한 혼합 증강 종료 설정과 Trainer 설정이 다릅니다.")
        alb = getattr(trainer.args, "augmentations", None)
        if no_albumentations and alb != []:
            raise RuntimeError("Albumentations 비활성화 요청이 Trainer에 그대로 적용되지 않았습니다.")
        alb_mode = "off_requested" if no_albumentations else "default_if_installed" if alb is None else (
            "off_configured" if isinstance(alb, list) and not alb else "custom_configured")
        active_mix.update(key for key in MIX_AUGMENT_KEYS if (number(actual.get(key)) or 0) > 0)
        last_n = int(actual.get("close_mosaic") or 0)
        planned = max(1, int(trainer.epochs) - last_n + 1) if last_n > 0 and active_mix else None
        schedule.update(planned_off_epoch=planned, observed_off_epoch=None,
                        status="pending" if planned is not None else "no_active_mix" if not active_mix else "auto_close_disabled",
                        initial_mix_probabilities=mix_transform_probabilities(dataset),
                        scope="Trainer main-process 변환 트리의 확률을 첫 배치 callback에서 확인; 샘플별 실제 적용 횟수 아님")
        update_config(rect=actual_rect, train_batch_shapes_wh=[list(shape) for shape in shapes],
                      train_batch_shapes_source=shape_source, training_augmentation_initial=actual,
                      albumentations_mode=alb_mode, augmentation_schedule=schedule)
        print(f"학습 배치 {'설정 크기' if not actual_rect else '입력 크기'} (가로×세로): {shapes}", flush=True)
        print(f"YOLO 증강 초기 설정: {actual}", flush=True)
        if planned is not None:
            print(f"혼합 증강 종료 예정 | epoch {planned} 시작 (patience={trainer.args.patience}로 더 일찍 종료 가능)", flush=True)

    def observe_mix_close(trainer):
        nonlocal last_batch_epoch, checked_epoch
        epoch = int(trainer.epoch) + 1
        last_batch_epoch = max(last_batch_epoch, epoch)
        planned = schedule.get("planned_off_epoch")
        if planned is None or epoch < planned or checked_epoch == epoch or schedule.get("observed_off_epoch") is not None:
            return
        checked_epoch = epoch
        observed = mix_transform_probabilities(trainer.train_loader.dataset)
        schedule["last_checked_epoch"] = epoch
        schedule["last_observed_mix_probabilities"] = observed
        # args 값만으로 종료를 확정하지 않는다. 실제 변환 p를 확인할 수 없으면 미검증으로 남긴다.
        if active_mix.issubset(observed) and all(observed[key] == 0 for key in active_mix):
            schedule.update(observed_off_epoch=epoch, status="verified_off")
            print(f"혼합 증강 종료 확인 | epoch {epoch} | {observed}", flush=True)
        else:
            schedule["status"] = "not_verified"
            if epoch == planned:
                print(f"주의: 혼합 증강 종료를 변환 트리에서 확인하지 못했습니다: {observed}. 학습은 계속합니다.", file=sys.stderr, flush=True)
        update_config(augmentation_schedule=schedule)

    def finish_augmentation(trainer):
        planned = schedule.get("planned_off_epoch")
        if planned is not None and schedule.get("observed_off_epoch") is None:
            schedule["status"] = "not_reached" if last_batch_epoch < planned else "not_verified"
            update_config(augmentation_schedule=schedule)
            print(f"혼합 증강 종료 상태: {schedule['status']} | 예정 {planned} / 마지막 학습 배치 epoch {last_batch_epoch}", flush=True)

    model.add_callback("on_train_start", record_batch_shapes)
    model.add_callback("on_train_batch_start", observe_mix_close)
    model.add_callback("on_train_end", finish_augmentation)


def decode_output(boxes, labels, scores):
    return [(int(label), score, box) for box, label, score in zip(boxes, labels, scores, strict=True)]


def validate_post_nms_iou(value):
    """None은 추가 NMS 비활성화. 숫자는 예측 상자끼리의 IoU 기준이다."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 < value <= 1:
        raise ValueError("추가 NMS IoU는 0 초과 1 이하의 유한한 숫자여야 합니다. 끄려면 --no-post-nms를 사용하세요.")
    return float(value)


def post_nms_argument(value):
    try:
        return validate_post_nms_iou(float(value))
    except (TypeError, ValueError) as error:
        raise argparse.ArgumentTypeError(str(error)) from error


def resolve_post_nms(requested=USE_SAVED_POST_NMS, config=None):
    # 명시한 CLI 설정 > 저장된 설정 > 기본 OFF. 구버전 누락을 0.90으로 대체하지 않는다.
    value = (config or {}).get("post_nms_iou", DEFAULT_POST_NMS_IOU) if requested is USE_SAVED_POST_NMS else requested
    return validate_post_nms_iou(value)


def resolve_tta_hflip(requested=USE_SAVED_TTA_HFLIP, config=None):
    """명시한 CLI 설정 > 저장된 config 설정 > 기본 False."""
    if requested is USE_SAVED_TTA_HFLIP:
        return bool((config or {}).get("tta_hflip", False))
    return bool(requested)


def fuse_hflip_wbf(orig_objects, flip_objects, width, height, *, iou_thr=0.55, max_det=100):
    """원본 예측과 좌우 반전(Horizontal Flip) 복원 예측을 동일 클래스끼리 신뢰도 가중 평균(WBF)한다.

    - 두 뷰 모두에서 잡힌 상자(IoU >= iou_thr): 네 경계 좌표를 score 가중 평균하고 score = (s1 + s2) / 2
    - 한 뷰에서만 잡힌 상자(주로 극저신뢰도 꼬리 예측): 좌표 유지, 2뷰 평균 기준에 맞춰 score = s / 2
    이를 통해 좌우 경계 비대칭 오차와 1~3px 분산을 줄이면서 TP/FP 순위 일관성을 유지한다.
    """
    clusters = []
    # view 0 = orig, view 1 = unflipped hflip
    tagged = [(0, cid, float(score), list(bbox)) for cid, score, bbox in orig_objects]
    tagged.extend((1, cid, float(score), list(bbox)) for cid, score, bbox in flip_objects)
    tagged.sort(key=lambda item: -item[2])

    for view_id, cid, score, bbox in tagged:
        best_idx = None
        best_iou = iou_thr
        for idx, cluster in enumerate(clusters):
            if cluster["cid"] != cid or view_id in cluster["views"]:
                continue
            iou = box_iou_xyxy(bbox, cluster["mean_box"])
            if iou >= best_iou:
                best_iou = iou
                best_idx = idx
        if best_idx is None:
            clusters.append(dict(
                cid=cid,
                views={view_id},
                items=[(score, bbox)],
                mean_box=list(bbox),
            ))
        else:
            cluster = clusters[best_idx]
            cluster["views"].add(view_id)
            cluster["items"].append((score, bbox))
            w_sum = sum(s for s, _ in cluster["items"])
            cluster["mean_box"] = [
                sum(s * b[k] for s, b in cluster["items"]) / w_sum
                for k in range(4)
            ]

    fused = []
    for cluster in clusters:
        total_score = sum(s for s, _ in cluster["items"]) / 2.0
        x1, y1, x2, y2 = cluster["mean_box"]
        x1 = min(max(0.0, x1), float(width))
        y1 = min(max(0.0, y1), float(height))
        x2 = min(max(0.0, x2), float(width))
        y2 = min(max(0.0, y2), float(height))
        if 0 < total_score <= 1 and 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height:
            fused.append((cluster["cid"], total_score, [x1, y1, x2, y2]))
    fused.sort(key=lambda item: -item[1])
    return fused[:max_det]


def box_iou_xyxy(a, b):
    """원본 픽셀 xyxy 상자 2개의 교집합 면적 / 합집합 면적."""
    intersection = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0.0


def class_agnostic_post_nms(objects, iou_threshold=DEFAULT_POST_NMS_IOU):
    """한 사진의 [(class_id, score, xyxy), ...]에서 클래스와 무관하게 겹치는 예측을 억제한다.

    신뢰도가 높은 예측부터 보존한다. 점수가 같으면 기존 순서가 앞선 예측을 남긴다.
    살아남은 예측의 클래스·신뢰도·좌표·원래 순서는 바꾸지 않는다.
    정답 라벨을 참조하지 않고, 서로 다른 사진의 상자를 비교하지 않는다.
    """
    threshold = validate_post_nms_iou(iou_threshold)
    if threshold is None or len(objects) < 2:
        return list(objects)
    kept = []
    for index in sorted(range(len(objects)), key=lambda i: -objects[i][1]):
        box = objects[index][2]
        if any(box_iou_xyxy(box, objects[other][2]) >= threshold for other in kept):
            continue
        kept.append(index)
    return [objects[index] for index in sorted(kept)]


def _raw_predict_stream(model, manifest, args, device, conf_threshold, decode=decode_output):
    results = model.predict(str(manifest), stream=True, imgsz=args.image_size, batch=args.batch_size,
                            conf=conf_threshold, max_det=args.max_detections, device=device, verbose=False, save=False)
    raw = {}
    for result in results:
        boxes = result.boxes.cpu()
        height, width = result.orig_shape
        objects = []
        for cid, score, bbox in decode(boxes.xyxy.tolist(), boxes.cls.tolist(), boxes.conf.tolist()):
            x1, y1, x2, y2 = bbox
            if 0 < score <= 1 and 0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height:
                objects.append((cid, score, bbox))
        raw[Path(result.path).name] = (width, height, objects)
    return raw


def predict(model, rows, manifest, args, device, conf_threshold, decode=decode_output):
    from concurrent.futures import ThreadPoolExecutor
    from tempfile import TemporaryDirectory
    from PIL import Image, ImageOps

    unsharp = normalize_unsharp_config(getattr(args, "unsharp_mask", None))
    use_tta_hflip = resolve_tta_hflip(getattr(args, "tta_hflip", False))

    if not unsharp["enabled"]:
        # 검증 사진 목록을 넘겨 추론 결과를 한 장씩 읽는다.
        manifest.write_text("".join(f"{row['path'].resolve()}\n" for row in rows), encoding="utf-8")
        raw_orig = _raw_predict_stream(model, manifest, args, device, conf_threshold, decode=decode)
        raw_flip = None
        if use_tta_hflip and rows:
            with TemporaryDirectory(dir=manifest.parent, prefix=".hflip_tta_") as tmp_dir:
                tmp_root = Path(tmp_dir)
                flip_paths = []
                for idx, row in enumerate(rows):
                    src = row["path"].resolve()
                    dst = tmp_root / f"{idx:05d}__{src.name}"
                    with Image.open(src) as img:
                        flipped = ImageOps.mirror(img)
                        flipped.save(dst)
                    flip_paths.append((src.name, dst))
                flip_manifest = tmp_root / "flip_manifest.txt"
                flip_manifest.write_text("".join(f"{dst}\n" for _, dst in flip_paths), encoding="utf-8")
                flip_stream = _raw_predict_stream(model, flip_manifest, args, device, conf_threshold, decode=decode)
                raw_flip = {}
                for orig_name, dst in flip_paths:
                    w, h, objs = flip_stream[dst.name]
                    unflipped = []
                    for cid, score, bbox in objs:
                        fx1, y1, fx2, y2 = bbox
                        x1, x2 = float(w) - fx2, float(w) - fx1
                        if 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h:
                            unflipped.append((cid, score, [x1, y1, x2, y2]))
                    raw_flip[orig_name] = unflipped
    else:
        # 학습 시 사용한 것과 100% 동일한 Unsharp Masking을 추론 입력(검증/테스트)에도 적용한다.
        raw_orig = {}
        raw_flip = {} if (use_tta_hflip and rows) else None
        if rows:
            with TemporaryDirectory(dir=manifest.parent, prefix=".unsharp_infer_") as tmp_dir:
                tmp_root = Path(tmp_dir)
                sharp_entries = []
                for idx, row in enumerate(rows):
                    src = row["path"].resolve()
                    dst = tmp_root / f"{idx:05d}__{src.name}"
                    sharp_entries.append((src.name, src, dst))
                workers = min(8, max(2, (os.cpu_count() or 4)))
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    list(pool.map(lambda item: apply_unsharp_image_file(item[1], item[2], unsharp), sharp_entries))
                manifest.write_text("".join(f"{dst}\n" for _, _, dst in sharp_entries), encoding="utf-8")
                sharp_stream = _raw_predict_stream(model, manifest, args, device, conf_threshold, decode=decode)
                for orig_name, _, dst in sharp_entries:
                    raw_orig[orig_name] = sharp_stream[dst.name]

                if use_tta_hflip:
                    flip_paths = []
                    for idx, (orig_name, _, sharp_dst) in enumerate(sharp_entries):
                        fdst = tmp_root / f"flip_{idx:05d}__{orig_name}"
                        with Image.open(sharp_dst) as img:
                            ImageOps.mirror(img).save(fdst)
                        flip_paths.append((orig_name, fdst))
                    flip_manifest = tmp_root / "flip_manifest.txt"
                    flip_manifest.write_text("".join(f"{fdst}\n" for _, fdst in flip_paths), encoding="utf-8")
                    flip_stream = _raw_predict_stream(model, flip_manifest, args, device, conf_threshold, decode=decode)
                    for orig_name, fdst in flip_paths:
                        w, h, objs = flip_stream[fdst.name]
                        unflipped = []
                        for cid, score, bbox in objs:
                            fx1, y1, fx2, y2 = bbox
                            x1, x2 = float(w) - fx2, float(w) - fx1
                            if 0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h:
                                unflipped.append((cid, score, [x1, y1, x2, y2]))
                        raw_flip[orig_name] = unflipped

    predictions = {}
    post_nms_iou = resolve_post_nms(getattr(args, "post_nms_iou", USE_SAVED_POST_NMS))
    before_count = after_count = 0
    for name, (width, height, objects) in raw_orig.items():
        if raw_flip is not None:
            objects = fuse_hflip_wbf(objects, raw_flip.get(name, []), width, height,
                                     max_det=args.max_detections)
        # YOLO 자체 추론/NMS 설정은 변경하지 않는다. 최종 반환 상자에만 추가 NMS 적용.
        before_count += len(objects)
        objects = class_agnostic_post_nms(objects, post_nms_iou)
        after_count += len(objects)
        predictions[name] = objects
    if post_nms_iou is not None:
        print(f"추가 NMS | IoU {post_nms_iou:.3f} | 예측 {before_count} → {after_count}개 | 제거 {before_count - after_count}개", flush=True)
    return predictions


def validation_ids(rows):
    # 팀 번호가 확정되기 전 쓰는 규칙. 검증 사진 이름을 정렬한 뒤 1부터 매긴다.
    return {name: i for i, name in enumerate(sorted(row["name"] for row in rows), 1)}


def xywh(box):
    x1, y1, x2, y2 = box
    return [x1, y1, x2 - x1, y2 - y1]


def save_validation_predictions(work, predictions, names, audit, args, device, best):
    """오류 분석기의 공통 원본 약 ID / score / xyxy 형식. 실제 팀 최종 평가에 사용한 예측만 저장."""
    with Path(best).open("rb") as file:
        weight_hash = hashlib.file_digest(file, "sha256").hexdigest()
    path = work / "validation_predictions.json"
    save_json(path, dict(schema_version=1, model=work.parent.name, split="val",
                         dataset_id=audit["dataset_id"], split_id=audit["split_id"],
                         training_provenance_verified=True, raw_conf_threshold=args.conf_threshold,
                         inference_settings=dict(image_size=args.image_size, image_size_mode=args.image_size_mode,
                                                 batch_size=args.batch_size, max_detections=args.max_detections,
                                                 conf_threshold=args.conf_threshold, post_nms_iou=args.post_nms_iou,
                                                 tta_hflip=bool(getattr(args, "tta_hflip", False)),
                                                 unsharp_mask=normalize_unsharp_config(getattr(args, "unsharp_mask", None)),
                                                 post_nms_policy="training_final", device=device),
                         best_weights_path=str(Path(best).resolve()), best_weights_sha256=weight_hash,
                         predictions={name:[dict(category_id=int(names[cid]), score=float(score), xyxy=list(box))
                                            for cid,score,box in objects] for name,objects in predictions.items()}))
    return path


def score_combined(rows, predictions, names, *, category_ids=None):
    """팀과 동일한 COCO bbox 평균. 검증 정답이 있는 약 종류를 실제 118종 번호표에서 찾는다."""
    from contextlib import redirect_stdout
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    image_ids = validation_ids(rows)
    if image_ids.keys() != predictions.keys():
        raise ValueError("검증 사진과 예측 파일명 목록이 다릅니다.")
    truth, detected = [], []
    classes = sorted({cid for row in rows for cid in row["labels"]})
    if not classes:
        raise ValueError("검증 정답 객체가 없어 팀 mAP를 계산할 수 없습니다.")
    if category_ids is not None:
        if not category_ids or not set(category_ids).issubset(classes):
            raise ValueError("평가할 모든 공통 클래스의 정답이 해당 분할에 있어야 합니다.")
    for row in rows:
        image_id = image_ids[row["name"]]
        for cid, box in zip(row["labels"], row["boxes"], strict=True):
            bbox = xywh(box)
            truth.append(dict(id=len(truth)+1, image_id=image_id, category_id=cid, bbox=bbox,
                              area=bbox[2]*bbox[3], iscrowd=0))
        for cid, confidence, box in predictions[row["name"]]:
            if cid not in names or not (0 <= confidence <= 1):
                raise ValueError(f"검증 예측의 약 번호 또는 신뢰도가 잘못됐습니다: {row['name']}")
            detected.append(dict(image_id=image_id, category_id=cid, bbox=xywh(box), score=confidence))
    if not detected:
        return dict(map50=0., map50_95=0., map75_95=0.)
    with redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = dict(info={}, images=[dict(id=i) for i in image_ids.values()],
                          categories=[dict(id=i, name=names[i]) for i in classes], annotations=truth)
        gt.createIndex()
        scorer = COCOeval(gt, gt.loadRes(detected), "bbox")
        if category_ids is not None:
            scorer.params.catIds = sorted(set(category_ids))
        scorer.evaluate()
        scorer.accumulate()
    precision = scorer.eval["precision"][:, :, :, 0, -1]
    def average(array):
        return float(array[array >= 0].mean())
    return dict(map50=average(precision[0]), map50_95=average(precision), map75_95=average(precision[5:]))


# 추가 진단: 학습 중에는 last.pt의 필요한 시점만 복사한다.
# 학습 완료 후 동일 체크포인트로 train/val 전체를 추론하고 공통 클래스만 COCO 채점한다.
class DiagnosticSnapshots:
    def __init__(self, work, interval):
        self.work = Path(work)
        self.interval = interval
        self.folder = self.work / "diagnostic_checkpoints"
        self.paths = {}
        self.errors = {}
        self.last_saved_epoch = None

    def capture(self, source, epoch):
        import shutil
        from tempfile import NamedTemporaryFile
        tmp = None
        try:
            source = Path(source)
            if not source.is_file() or source.stat().st_size == 0:
                raise FileNotFoundError(f"체크포인트 없음: {source}")
            self.folder.mkdir(parents=True, exist_ok=True)
            path = self.folder / f"epoch_{epoch:04d}.pt"
            with NamedTemporaryFile(dir=self.folder, suffix=".tmp", delete=False) as file:
                tmp = Path(file.name)
            shutil.copyfile(source, tmp)
            tmp.replace(path)
            self.paths[epoch] = path
            self.errors.pop(epoch, None)
        except OSError as error:
            self.errors[epoch] = str(error)
            print(f"추가 진단 체크포인트 보존 실패 | epoch {epoch}: {error}", file=sys.stderr, flush=True)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)

    def on_model_save(self, trainer):
        epoch = int(trainer.epoch) + 1
        self.last_saved_epoch = epoch
        if self.interval and (epoch == 1 or epoch % self.interval == 0 or
                              epoch >= int(trainer.epochs) or bool(getattr(trainer, "stop", False))):
            self.capture(trainer.last, epoch)

    def ensure_final(self, last_path, actual_epoch):
        # 조기 종료의 마지막 실제 에포크도 반드시 포함. best.pt를 마지막으로 오인하지 않는다.
        if self.interval and actual_epoch and actual_epoch not in self.paths:
            if self.last_saved_epoch == actual_epoch:
                self.capture(last_path, actual_epoch)
            else:
                self.errors[actual_epoch] = "실제 마지막 에포크의 저장 callback 미확인; 오래된 last.pt를 사용하지 않음"


def diagnostic_infer(model, rows, directory, args, device):
    from collections import defaultdict
    physical = defaultdict(list)
    for row in rows:
        physical[row["path"].resolve().name].append(row)
    predictions = {}
    for index in range(max(map(len, physical.values()), default=0)):
        group = [items[index] for items in physical.values() if index < len(items)]
        found = predict(model, group, directory / f"images_{index+1}.txt", args, device, args.conf_threshold)
        if set(found) != {row["path"].resolve().name for row in group}:
            raise ValueError("추가 진단의 추론 파일명 목록이 요청과 다릅니다.")
        for row in group:
            predictions[row["name"]] = found[row["path"].resolve().name]
    if set(predictions) != {row["name"] for row in rows}:
        raise ValueError("추가 진단의 전체 사진 목록 불일치")
    return predictions


def run_common_diagnostics(work, snapshots, rows, names, common, args, device, detector_factory, actual_epochs):
    """진단 실패는 기존 학습/최종 검증/제출 결과를 잃게 하지 않는다. 실패한 체크포인트는 보존."""
    import gc
    from time import perf_counter
    from types import SimpleNamespace
    if not snapshots.interval:
        return {"status": "disabled", "epochs": [], "seconds": 0.0}
    expected = sorted({1, actual_epochs, *range(snapshots.interval, actual_epochs+1, snapshots.interval)} - {0}) if actual_epochs else []
    results, failures = [], {}
    # 요청한 최종 평가와 같은 추론 크기/신뢰도/후처리 사용. 메모리 한계에 맞는 실제 배치 사용.
    settings = SimpleNamespace(image_size=args.image_size, batch_size=args.batch_size,
                               conf_threshold=args.conf_threshold, max_detections=args.max_detections,
                               post_nms_iou=args.post_nms_iou,
                               unsharp_mask=normalize_unsharp_config(getattr(args, "unsharp_mask", None)))
    fields = ("epoch", "train_common_map50_95", "val_common_map50_95", "post_training_diagnostic_seconds")
    start = perf_counter()
    path = work / "diagnostic_metrics.csv"
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for epoch in expected:
            checkpoint = snapshots.paths.get(epoch)
            if checkpoint is None or not checkpoint.is_file():
                failures[str(epoch)] = snapshots.errors.get(epoch, "체크포인트 미보존")
                continue
            detector = None
            started = perf_counter()
            try:
                detector = detector_factory(str(checkpoint))
                pairs = enumerate(detector.names) if isinstance(detector.names, list) else detector.names.items()
                if getattr(detector, "task", None) != "detect" or {int(k):str(v) for k,v in pairs} != names:
                    raise ValueError("진단 체크포인트의 모델 종류/클래스 번호표 불일치")
                scores = {}
                for split in ("train", "val"):
                    directory = work / "diagnostic_manifests" / f"epoch_{epoch:04d}" / split
                    directory.mkdir(parents=True, exist_ok=True)
                    predictions = diagnostic_infer(detector, rows[split], directory, settings, device)
                    scores[split] = score_combined(rows[split], predictions, names, category_ids=common)["map50_95"]
                    del predictions
                row = dict(epoch=epoch, train_common_map50_95=scores["train"], val_common_map50_95=scores["val"],
                           post_training_diagnostic_seconds=perf_counter()-started)
                writer.writerow(row)
                file.flush()
                results.append(row)
                print(f"추가 진단 epoch {epoch} | 공통 {len(common)}종 mAP 학습 {scores['train']:.4f} / 검증 {scores['val']:.4f} | {row['post_training_diagnostic_seconds']:.1f}초", flush=True)
                # 성공한 임시 복사본만 삭제. 원래 fit/weights/best.pt와 last.pt는 건드리지 않는다.
                try:
                    checkpoint.unlink()
                except OSError as error:
                    print(f"진단 임시 파일 정리 실패: {error}", file=sys.stderr)
            except (OSError, ValueError, KeyError, TypeError, ImportError, RuntimeError) as error:
                failures[str(epoch)] = str(error)
                print(f"추가 진단 실패 | epoch {epoch}: {error}", file=sys.stderr, flush=True)
            finally:
                del detector
                gc.collect()
    summary = dict(status="completed" if expected and not failures else "partial" if results else "unavailable",
                   requested_epochs=expected, epochs=[row["epoch"] for row in results], failures=failures,
                   seconds=perf_counter()-start, common_class_ids=list(common),
                   common_category_ids=[int(names[cid]) for cid in common],
                   dataset_partitions={split:len(rows[split]) for split in ("train","val")},
                   inference_settings=vars(settings), device=str(device),
                   scope="학습 완료 후 저장 체크포인트의 추가 추론 및 채점. 학습 총시간과 별개; 임시 체크포인트 복사 시간은 학습 시간에 포함.")
    save_json(work / "diagnostic_summary.json", summary)
    return summary


def comparison_row(folder):
    """한 번의 완료된 YOLO 실행에서 설정과 같은 최고 가중치에 대응하는 점수를 읽는다."""
    config = json.loads((folder / "config.json").read_text(encoding="utf-8-sig"))
    if not isinstance(config, dict):
        raise ValueError("config.json이 설정 객체가 아닙니다.")
    model = config.get("model_name")
    if config.get("runner") != "pill_yolo_team" and model not in DETECTION_MODELS:
        return None
    metrics = json.loads((folder / "metrics.json").read_text(encoding="utf-8-sig"))
    if not isinstance(metrics, dict):
        raise ValueError("metrics.json이 점수 객체가 아닙니다.")
    map50_95, map50 = number(metrics.get("map50_95")), number(metrics.get("map50"))
    if not model or map50_95 is None or map50 is None:
        raise ValueError("모델 이름이나 팀 검증 mAP가 누락되었습니다.")
    precision, recall = best_validation_pr(metrics, folder / "fit" / "results.csv")

    mode = None
    if config.get("image_size_mode") == "original":
        mode = ("original+augment" if config.get("geometry_augment") is True else
                "original+custom" if config.get("augmentation_mode") == "custom" else
                "original+square" if config.get("square_requested") is True else "original")
    elif config.get("rect") is True:
        mode = "rect"
    elif config.get("rect") is False:
        mode = "square"

    shapes = config.get("train_batch_shapes_wh") or []
    row = dict(model=model, team_map50_95=map50_95, team_map50=map50,
                team_map75_95=number(metrics.get("map75_95")),
                ultralytics_precision=precision, ultralytics_recall=recall,
                epochs_requested=config.get("epochs"), best_epoch=metrics.get("best_epoch"),
                batch_requested=config.get("batch_size"), batch_actual=metrics.get("train_batch_size"),
                image_size=config.get("image_size"), input_mode=mode,
                train_batch_shapes_wh=" / ".join(f"{width}x{height}" for width, height in shapes),
                seed=config.get("seed"), split_id=config.get("split_id") or metrics.get("split_id"),
                dataset_id=config.get("dataset_id") or metrics.get("dataset_id"),
                validation_images=metrics.get("num_eval_images"), validation_classes=metrics.get("num_val_classes"),
                optimizer=config.get("optimizer"), learning_rate=config.get("learning_rate"),
                device=config.get("device"), weights=config.get("weights"), member=config.get("member_name"),
                post_nms=("기록 없음" if "post_nms_iou" not in metrics else
                          "off" if metrics["post_nms_iou"] is None else str(metrics["post_nms_iou"])),
                run=str(folder))
    timing, _ = read_timing(folder, metrics)
    row.update(timing)
    row.update(train_eval_every=config.get("train_eval_every"),
               post_training_diagnostic_seconds_total=metrics.get("post_training_diagnostic_seconds_total"),
               post_training_diagnostic_status=metrics.get("post_training_diagnostic_status"))
    row.update(freeze_metadata(config, metrics, folder))
    row.update(augmentation_metadata(config))
    return row


def save_comparison_csv(rows, path):
    """동시에 비교하거나 저장 중 중단되어도 기존 CSV에 반쪽짜리 표를 남기지 않는다."""
    from tempfile import NamedTemporaryFile

    temp = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8-sig", newline="", dir=path.parent,
                                prefix=".comparison-", suffix=".tmp", delete=False) as f:
            temp = Path(f.name)
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def show_comparison(root):
    """저장된 실험마다 한 행을 출력하고 선택한 결과 폴더 아래에 comparison.csv를 작성한다."""
    rows = []
    for pattern in ("*/metrics.json", "*/*/metrics.json"):
        for path in root.glob(pattern):
            if not path.with_name("config.json").is_file():
                continue
            try:
                row = comparison_row(path.parent)
                if row is not None:
                    rows.append(row)
            except (OSError, ValueError, KeyError, TypeError, csv.Error) as error:
                print(f"검증 기록을 읽을 수 없습니다: {path.parent} ({error})", file=sys.stderr)
    if not rows:
        print(f"저장된 YOLO 검증 점수를 찾을 수 없습니다: {root.resolve()}")
        return
    rows.sort(key=lambda row: (-(row["team_map75_95"] if row["team_map75_95"] is not None else -1.0), -row["team_map50_95"], row["run"]))
    print("팀 로컬 검증 점수 (mAP75–95 높은 순)")
    print("mAP는 팀 평가, Precision·Recall은 최고 가중치 에포크의 Ultralytics 검증값입니다. "
          "표의 - 및 CSV의 빈칸은 기록 없음입니다.")
    split_ids = {row["split_id"] for row in rows if row["split_id"]}
    dataset_ids = {row["dataset_id"] for row in rows if row["dataset_id"]}
    if len(split_ids) > 1 or len(dataset_ids) > 1:
        print("데이터 또는 사진 분할이 다른 실험이 있습니다. CSV에서 dataset_id와 split_id가 같은 행끼리 비교하세요.")
    print("시간 합계는 에포크 학습·검증·저장을 포함합니다. 준비·종료 후 재평가·제출·보고서는 제외하며, "
          "이전 train_time_sec는 CSV의 legacy_train_time_sec에 별도로 둡니다.")
    print("model     mAP50–95   mAP50  mAP75–95  Precision  Recall  epochs  best  batch(req/used)  size  mode      seed  split     total(h:m:s)  epoch_avg(s)  freeze / 해제  학습가능%(초기→최종)  CUDA peak MiB  member  run")
    for row in rows:
        # 터미널에서만 자릿수를 줄인다. CSV에는 저장되어 있던 정밀도의 수치를 쓴다.
        scores = [f"{row[key]:.4f}" if row[key] is not None else "-"
                  for key in ("team_map50_95", "team_map50", "team_map75_95", "ultralytics_precision", "ultralytics_recall")]
        info = {key: "-" if value is None else str(value) for key, value in row.items()}
        batch = f"{info['batch_requested']}/{info['batch_actual']}"
        total = format_duration(row["training_total_seconds"]) if row["training_total_seconds"] is not None else "-"
        average = f"{row['epoch_seconds_mean']:.1f}" if row["epoch_seconds_mean"] is not None else "-"
        freeze_label = info["freeze_requested"]
        if row["freeze_unfreeze_after"] is not None:
            freeze_label += "→0@" + (str(row["freeze_unfreeze_epoch"]) if row["freeze_unfreeze_epoch"] is not None else "미해제")
        ratios = "→".join(f"{row[key]:.2f}" if row[key] is not None else "-"
                          for key in ("freeze_initial_trainable_pct", "freeze_final_trainable_pct"))
        peak = f"{row['cuda_train_peak_allocated_mib']:.1f}" if row['cuda_train_peak_allocated_mib'] is not None else "-"
        print(f"{info['model']:<8}  {scores[0]:>7}  {scores[1]:>6}  {scores[2]:>8}  {scores[3]:>9}  {scores[4]:>6}  "
              f"{info['epochs_requested']:>6}  {info['best_epoch']:>4}  {batch:^15}  {info['image_size']:>4}  "
              f"{info['input_mode']:<8}  {info['seed']:>4}  {info['split_id'][:8]:<8}  {total:>12}  {average:>12}  "
              f"{freeze_label}  {ratios}  {peak}  {info['member']}  {info['run']}")

    path = root / "comparison.csv"
    try:
        save_comparison_csv(rows, path)
    except OSError as error:
        print(f"비교 CSV를 저장할 수 없습니다: {path} ({error})", file=sys.stderr)
    else:
        print(f"실험 결과표 {path.resolve()}")


# 저장된 에포크 기록을 읽어 한 파일로 열 수 있는 HTML 보고서를 만든다.

FIELDS = (
    "run model source epochs_requested batch_requested batch_used image_size seed split epochs_logged "
    "last_logged_epoch curve_peak_epoch curve_peak_map50_95 final_logged_map50_95 peak_minus_final "
    "saved_best_epoch team_map50_95 team_map50 precision recall pr_method pr_conf_threshold "
    "ultralytics_precision ultralytics_recall loss_pairs chart note "
    "common_category_ids paired_map_epochs paired_loss_epochs train_loss_epochs "
    "train_images train_objects train_classes val_images val_objects val_classes "
    "train_eval_every diagnostic_seconds_total diagnostic_seconds_mean diagnostic_times_logged "
    "timing_status epochs_completed training_total_seconds epoch_seconds_mean epoch_seconds_min epoch_seconds_max "
    "train_seconds_total validation_seconds_total timing_scope legacy_train_time_sec "
    "lr_scheduler initial_lr last_epoch_lr_used final_next_lr best_epoch_lr_used lr_reduction_count lr_reduction_epochs "
    "post_training_diagnostic_seconds_total post_training_diagnostic_times_logged"
).split() + list(FREEZE_FIELDS) + list(AUGMENTATION_FIELDS)
SCORE_KEYS = {
    "map50_95": "map50_95", "map50": "map50",
    "metrics/map50-95(b)": "map50_95", "metrics/map50(b)": "map50",
    "metrics/map50-95": "map50_95", "metrics/map50": "map50",
    "metrics/precision(b)": "ultralytics_precision", "metrics/recall(b)": "ultralytics_recall",
    "metrics/precision": "ultralytics_precision", "metrics/recall": "ultralytics_recall",
    "precision": "precision", "recall": "recall", "pr_conf_threshold": "pr_conf_threshold",
    "train_common_map50_95": "train_common_map50_95",
    "val_common_map50_95": "val_common_map50_95",
}
COMMON_MAP = ("train_common_map50_95", "val_common_map50_95")
PAIRED_LOSS = ("train_eval_loss", "val_eval_loss")
FASTER_LOSSES = {"train_loss", *PAIRED_LOSS}
TRAIN_COLOR, VAL_COLOR = "#1965a8", "#b54916"


def discover(root):
    """팀 실행 폴더만 찾고, 변환된 사진과 라벨 폴더는 탐색에서 제외한다."""
    for location, dirs, files in os.walk(root):
        folder = Path(location)
        history = (folder / "fit" / "results.csv").is_file() or "epoch_metrics.csv" in files
        metadata = "config.json" in files or "metrics.json" in files
        if history or metadata:
            yield folder
            dirs.clear()
        else:
            dirs[:] = sorted(d for d in dirs if d not in {"yolo_data", "images", "labels", "weights", "overfit_report"})


def read_json(path, notes):
    if not path.is_file():
        notes.append(f"{path.name} 없음")
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict):
            raise ValueError("JSON 객체 형식이 아님")
        return data
    except (OSError, ValueError) as error:
        notes.append(f"{path.name} 읽기 실패 ({error})")
        return {}


def number(value):
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def read_history(path, notes):
    """키는 실제 CSV의 에포크 번호. 빈 셀·NaN·무한대는 점으로 그리지 않는다."""
    epochs = {}
    duplicates = bad_epochs = 0
    try:
        with path.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            columns = {}
            epoch_key = None
            for header in reader.fieldnames or []:
                key = header.strip().lower()
                if key == "epoch":
                    epoch_key = header
                elif key in SCORE_KEYS:
                    columns[header] = SCORE_KEYS[key]
                elif key in {"diagnostic_seconds", "lr_used", "next_lr", "lr_reduced"} or key in FASTER_LOSSES or re.fullmatch(r"(train|val)/[\w.-]*loss", key):
                    columns[header] = key
            if epoch_key is None:
                notes.append("에포크 열 없음")
                return epochs
            for row in reader:
                epoch = number(row.get(epoch_key))
                if epoch is None or not epoch.is_integer() or epoch < 1:
                    bad_epochs += 1
                    continue
                epoch = int(epoch)
                if epoch in epochs:
                    duplicates += 1
                values = {}
                for header, key in columns.items():
                    value = number(row.get(header))
                    if value is not None and (key not in SCORE_KEYS.values() or 0 <= value <= 1):
                        values[key] = value
                epochs[epoch] = values
    except (OSError, UnicodeError, csv.Error) as error:
        notes.append(f"{path.name} 읽기 실패 ({error})")
    if duplicates:
        notes.append(f"중복 에포크 {duplicates}행에 대해 마지막 행 사용")
    if bad_epochs:
        notes.append(f"에포크 번호가 잘못된 {bad_epochs}행 생략")
    if epochs and len(epochs) != max(epochs):
        notes.append("에포크 번호에 빈 구간 있음")
    return dict(sorted(epochs.items()))


def best_validation_pr(metrics, history_path):
    """best.pt가 선택된 에포크에 실제로 기록된 Ultralytics 검증 P와 R을 반환한다."""
    epoch = number(metrics.get("best_epoch"))
    if epoch is None or epoch < 1 or not epoch.is_integer():
        return None, None

    keys = ("ultralytics_precision", "ultralytics_recall")
    saved = {}
    for key in keys:
        value = number(metrics.get(key))
        if value is not None and 0 <= value <= 1:
            saved[key] = value
    if len(saved) < 2:
        # 이전 버전의 metrics.json에는 P/R이 없다. 같은 실행의 best_epoch 행만 사용한다.
        history = read_history(history_path, [])
        saved = {**history.get(int(epoch), {}), **saved}
    return saved.get(keys[0]), saved.get(keys[1])


def series(epochs, key):
    """빠진 에포크나 빈 값은 연결선을 끊어서 표시한다."""
    xs, ys = [], []
    for epoch, values in epochs.items():
        if xs and epoch > xs[-1] + 1:
            xs.append(xs[-1] + .5)
            ys.append(math.nan)
        xs.append(epoch)
        ys.append(values.get(key, math.nan))
    return xs, ys


def paired_history(epochs, keys):
    """두 값이 실제로 같은 에포크에 있을 때만 비교한다. 빈 행은 선을 끊는다."""
    return {e: row if all(k in row for k in keys) else {} for e, row in epochs.items()}


def draw(record, epochs, losses, out):
    active_scores = [key for key in ("map50_95", "map50") if any(key in row for row in epochs.values())]
    panels = []
    if record["paired_map_epochs"]:
        panels.append(("Common classes / same weights", "mAP50-95 (higher is better)",
                       paired_history(epochs, COMMON_MAP),
                       [(COMMON_MAP[0], "Train photos", TRAIN_COLOR), (COMMON_MAP[1], "Validation photos", VAL_COLOR)]))
    if record["train_loss_epochs"]:
        panels.append(("Training loss / during updates", "loss (lower is better)", epochs,
                       [("train_loss", "Training batches", TRAIN_COLOR)]))
    if record["paired_loss_epochs"]:
        panels.append(("Diagnostic loss / same weights", "loss (lower is better)",
                       paired_history(epochs, PAIRED_LOSS),
                       [(PAIRED_LOSS[0], "Train photos", TRAIN_COLOR), (PAIRED_LOSS[1], "Validation photos", VAL_COLOR)]))
    for loss in losses:
        curves = [(f"{stage}/{loss}", stage, color)
                  for stage, color in (("train", TRAIN_COLOR), ("val", VAL_COLOR))
                  if any(f"{stage}/{loss}" in row for row in epochs.values())]
        panels.append((loss, "loss (lower is better)", epochs, curves))
    if active_scores:
        valid_keys = list(epochs)
        cutoff = valid_keys[-min(len(valid_keys), max(5, (len(valid_keys) + 2) // 3))]
        tail = {e: v for e, v in epochs.items() if e >= cutoff}
        for title, displayed in (("Validation mAP / full history", epochs),
                                 (f"Validation mAP / epoch {cutoff} onward", tail)):
            curves = [(k, "mAP50-95" if k == "map50_95" else "mAP50",
                       "#08765f" if k == "map50_95" else "#64748b") for k in active_scores]
            panels.append((title, "mAP (higher is better)", displayed, curves))
    if any("epoch_seconds" in row for row in epochs.values()):
        curves = [("epoch_seconds", "Whole epoch (includes saving)", "#334155"),
                  ("train_seconds", "Training phase", TRAIN_COLOR),
                  ("validation_seconds", "Validation phase", VAL_COLOR)]
        if any(row.get("diagnostic_seconds", 0) > 0 for row in epochs.values()):
            curves.append(("diagnostic_seconds", "Additional diagnostics", "#7851a9"))
        panels.append(("Epoch elapsed time", "seconds", epochs, curves))
    if any("lr_used" in row for row in epochs.values()):
        panels.append(("Learning rate used in each epoch", "learning rate", epochs,
                       [("lr_used", "Applied learning rate", "#7c3aed")]))
    pr_keys = ("ultralytics_precision", "ultralytics_recall") if record["source"].startswith("YOLO") else ("precision", "recall")
    pr_curves = [(key, label, color) for key, label, color in (
        (pr_keys[0], "Precision", "#2563eb"), (pr_keys[1], "Recall", "#d97706")
    ) if any(key in row for row in epochs.values())]
    if pr_curves:
        panels.append(("Validation precision / recall", "score", epochs, pr_curves))
    if any("post_training_diagnostic_seconds" in row for row in epochs.values()):
        panels.append(("Post-training diagnostics / saved checkpoints", "seconds (excluded from training time)", epochs,
                       [("post_training_diagnostic_seconds", "Train + validation evaluation", "#7851a9")]))
    if any("freeze_trainable_pct" in row for row in epochs.values()):
        panels.append(("Trainable / frozen parameters", "% of model parameters", epochs,
                       [("freeze_trainable_pct", "Trainable", "#08765f"), ("freeze_frozen_pct", "Frozen", "#64748b")]))
    if any("cuda_train_peak_allocated_mib" in row for row in epochs.values()):
        panels.append(("CUDA peak memory / training phase", "MiB (PyTorch allocator)", epochs,
                       [("cuda_train_peak_allocated_mib", "Allocated", "#2563eb"),
                        ("cuda_train_peak_reserved_mib", "Reserved", "#64748b")]))
    if not panels:
        return ""

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    height = (len(panels) + 1) // 2
    fig, axes = plt.subplots(height, 2, figsize=(11.2, height * 2.95 + 0.9), squeeze=False,
                             layout="constrained")
    axes = list(axes.flat)
    fig.suptitle(f"{record['model']}   |   size {record['image_size'] or '?'}   |   "
                 f"training batch {record['batch_used'] or '?'}",
                 fontsize=15, fontweight="bold")
    for axis, (title, unit, displayed, curves) in zip(axes, panels):
        for key, label, color in curves:
            # 같은 점수에 두 점이 겹쳐도 검증 점의 속을 비워 학습 점이 보이게 한다.
            marker = "o" if color == VAL_COLOR else "."
            axis.plot(*series(displayed, key), color=color, label=label, lw=1.4, marker=marker,
                      ms=5, markerfacecolor="none" if color == VAL_COLOR else color,
                      drawstyle="steps-post" if key == "lr_used" or key.startswith("freeze_") else "default")
        peak_epoch = record["curve_peak_epoch"]
        if title.startswith("Validation mAP") and peak_epoch in displayed:
            axis.scatter(peak_epoch, record["curve_peak_map50_95"], marker="*", s=100, color="#08765f",
                         edgecolor="white", linewidth=.5, zorder=4, label="peak mAP50-95")
        if title.endswith("full history"):
            axis.set_ylim(-.015, 1.025)
        if title == "Trainable / frozen parameters":
            axis.set_ylim(-2, 102)
        unfreeze_epoch = record.get("freeze_unfreeze_epoch")
        if unfreeze_epoch is not None and unfreeze_epoch in displayed:
            axis.axvline(unfreeze_epoch, color="#7c3aed", linestyle="--", lw=1, label="Unfreeze")
        axis.set(title=title, xlabel="Epoch", ylabel=unit)
        axis.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#e3e6e8")
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(loc="best", fontsize=8, frameon=False)
    for extra in axes[len(panels):]:
        extra.set_visible(False)
    name = "run_" + hashlib.sha256(record["run"].encode()).hexdigest()[:12] + ".png"
    path = out / "charts" / name
    path.parent.mkdir(exist_ok=True)
    try:
        fig.savefig(path, dpi=125, facecolor="white")
    finally:
        plt.close(fig)
    return path.relative_to(out).as_posix()


def read_post_training_diagnostics(folder, epochs, notes):
    """YOLO의 학습 후 공통 클래스 진단 기록만 합친다. 에포크 점수/손실/시간은 덮어쓰지 않는다."""
    path = folder / "diagnostic_metrics.csv"
    if not path.is_file():
        return None, []
    measured = []
    try:
        with path.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            required = {"epoch", *COMMON_MAP, "post_training_diagnostic_seconds"}
            if not required.issubset(reader.fieldnames or []):
                raise ValueError("진단 필수 열 누락")
            seen = set()
            for row in reader:
                ep = number(row.get("epoch"))
                pair = {k:number(row.get(k)) for k in COMMON_MAP}
                seconds = number(row.get("post_training_diagnostic_seconds"))
                if (ep is None or not ep.is_integer() or int(ep) not in epochs or int(ep) in seen or
                        any(v is None or not 0 <= v <= 1 for v in pair.values()) or seconds is None or seconds < 0):
                    notes.append("추가 진단의 불완전·중복·미기록 에포크 행 생략")
                    continue
                ep = int(ep)
                seen.add(ep)
                epochs[ep].update(pair, post_training_diagnostic_seconds=seconds)
                measured.append(seconds)
    except (OSError, ValueError, csv.Error) as error:
        notes.append(f"diagnostic_metrics.csv 읽기 실패 ({error})")
    summary = read_json(folder / "diagnostic_summary.json", notes)
    total = number(summary.get("seconds"))
    if total is None or total < 0:
        total = None
    notes.append(f"YOLO 추가 진단: 학습 종료 후 동일 체크포인트로 공통 클래스 COCO 평가 · 상태 {summary.get('status', '미기록')} · 학습시간에 미포함")
    if summary.get("failures"):
        notes.append(f"진단 실패 에포크: {', '.join(map(str, summary['failures']))}")
    return total, measured


def inspect(folder, root, out):
    notes = []
    cfg = read_json(folder / "config.json", notes)
    metrics = read_json(folder / "metrics.json", notes)
    yolo = folder / "fit" / "results.csv"
    faster = folder / "epoch_metrics.csv"
    inferred = folder.name.rsplit("_20", 1)[0]
    model = str(cfg.get("model_name") or inferred)
    if not (yolo.is_file() or faster.is_file() or model.startswith(("yolo", "faster_rcnn", "local_"))):
        return None
    is_yolo = yolo.is_file() or (not faster.is_file() and not model.startswith("faster_rcnn"))
    path = yolo if is_yolo else faster
    source = "YOLO · Ultralytics" if is_yolo else "Faster R-CNN · 팀 평가"
    if is_yolo and isinstance(cfg.get("training_augmentation_initial"), dict):
        aug = cfg["training_augmentation_initial"]
        notes.append("YOLO 증강 초기 설정: " + ", ".join(f"{key}={value}" for key, value in aug.items()))
        schedule = cfg.get("augmentation_schedule") or {}
        if isinstance(schedule, dict) and schedule:
            notes.append(f"혼합 증강 종료 | 예정 epoch {schedule.get('planned_off_epoch')} · "
                         f"관측 epoch {schedule.get('observed_off_epoch')} · 상태 {schedule.get('status')}")
    epochs = {}
    if path.is_file():
        epochs = read_history(path, notes)
        if not epochs:
            notes.append("읽을 수 있는 에포크 없음")
    else:
        notes.append(f"에포크 기록 없음 ({path.relative_to(folder)})")
    post_total, post_times = read_post_training_diagnostics(folder, epochs, notes) if is_yolo else (None, [])
    keys = {key for row in epochs.values() for key in row}
    losses = sorted({key.split("/")[1] for key in keys if "/" in key})
    paired = [k for k in losses if any(f"train/{k}" in r and f"val/{k}" in r for r in epochs.values())]
    paired_map_epochs = sum(bool(row) for row in paired_history(epochs, COMMON_MAP).values())
    paired_loss_epochs = sum(bool(row) for row in paired_history(epochs, PAIRED_LOSS).values())
    train_loss_epochs = sum("train_loss" in r for r in epochs.values())
    common_ids = cfg.get("common_category_ids")
    if is_yolo:
        if not paired:
            notes.append("같은 에포크에 측정된 학습·검증 손실 쌍 기록 없음")
    else:
        if not paired_map_epochs:
            notes.append("공통 약 종류의 학습·검증 mAP 쌍 기록 없음")
        if not train_loss_epochs:
            notes.append("에포크별 평균 학습 손실 기록 없음")
        if not paired_loss_epochs:
            notes.append("에포크 종료 후 같은 가중치로 계산한 학습·검증 손실 쌍 기록 없음")
        else:
            paired.append("eval_loss")
    scores = {ep: row["map50_95"] for ep, row in epochs.items() if "map50_95" in row}
    peak = max(scores, key=scores.get) if scores else None  # 동률이면 가장 이른 에포크
    last = max(epochs, default=None)
    if len(scores) < len(epochs):
        notes.append("일부 에포크의 mAP50–95 누락")
    if last is not None and cfg.get("epochs") and number(cfg["epochs"]) and last < float(cfg["epochs"]):
        notes.append("설정한 에포크보다 기록이 짧음 (진행 중·조기 종료 등)")
    last_map = scores.get(last)
    batch_used = metrics.get("train_batch_size")
    if batch_used is None and not is_yolo:
        batch_used = cfg.get("batch_size")  # 팀 Faster R-CNN DataLoader는 고정 배치
    run = folder.relative_to(root).as_posix() if folder != root else folder.name
    record = dict(run=run, model=model, source=source, epochs_requested=cfg.get("epochs"),
                  batch_requested=cfg.get("batch_size"), batch_used=batch_used,
                  image_size=cfg.get("image_size"), seed=cfg.get("seed"), split=cfg.get("split_id"),
                  epochs_logged=len(epochs), last_logged_epoch=last, curve_peak_epoch=peak,
                  curve_peak_map50_95=scores.get(peak), final_logged_map50_95=last_map,
                  peak_minus_final=scores[peak]-last_map if peak is not None and last_map is not None else None,
                  saved_best_epoch=metrics.get("best_epoch"), team_map50_95=number(metrics.get("map50_95")),
                  team_map50=number(metrics.get("map50")), loss_pairs=",".join(paired), note=" · ".join(notes),
                  common_category_ids=",".join(map(str, common_ids)) if isinstance(common_ids, list) else None,
                  paired_map_epochs=paired_map_epochs, paired_loss_epochs=paired_loss_epochs,
                  train_loss_epochs=train_loss_epochs)
    record.update(precision=None, recall=None, pr_method=None, pr_conf_threshold=None,
                  ultralytics_precision=None, ultralytics_recall=None)
    if is_yolo:
        if "post_nms_iou" in metrics:
            threshold = metrics["post_nms_iou"]
            notes.append("최종 팀 mAP: 추가 NMS " + ("off" if threshold is None else f"IoU {threshold}")
                         + " · 에포크별 Ultralytics 점수/P/R 및 best 선택은 기존 방식 유지")
        # YOLO의 기존 전용 열도 유지하면서 통합 표가 읽는 공통 열에 같은 값을 연결한다.
        precision, recall = best_validation_pr(metrics, yolo)
        record.update(precision=precision, recall=recall,
                      ultralytics_precision=precision, ultralytics_recall=recall)
        if precision is not None or recall is not None:
            method = metrics.get("pr_method")
            record["pr_method"] = method if isinstance(method, str) and method.strip() else (
                "Ultralytics box validation, IoU 0.50, smoothed mean F1"
            )
            pr_source = metrics.get("pr_source")
            if isinstance(pr_source, str) and pr_source.strip():
                record["pr_method"] += f" · 저장된 출처: {pr_source}"
    else:
        # Faster R-CNN은 metrics.json의 팀 평가값을 사용한다. 없으면 같은 best_epoch의 행만 읽는다.
        best_epoch = number(metrics.get("best_epoch"))
        best_row = epochs.get(int(best_epoch), {}) if (
            best_epoch is not None and best_epoch >= 1 and best_epoch.is_integer()
        ) else {}
        for key in ("precision", "recall", "pr_conf_threshold"):
            value = number(metrics.get(key))
            if value is None or not 0 <= value <= 1:
                value = number(best_row.get(key))
            record[key] = value if value is not None and 0 <= value <= 1 else None
        if record["precision"] is not None or record["recall"] is not None:
            method = metrics.get("pr_method")
            record["pr_method"] = method if isinstance(method, str) and method.strip() else (
                "팀 평가 · 세부 P/R 계산 방식 기록 없음"
            )
    record["lr_scheduler"] = metrics.get("lr_scheduler", cfg.get("lr_scheduler"))
    for key in ("initial_lr", "last_epoch_lr_used", "final_next_lr", "best_epoch_lr_used", "lr_reduction_count"):
        value = number(metrics.get(key))
        if key == "initial_lr" and value is None:
            value = number(cfg.get("learning_rate"))
        record[key] = value if value is not None and value >= 0 else None
        if key == "lr_reduction_count" and record[key] is not None:
            record[key] = int(value) if value.is_integer() else None
    reduced_epochs = metrics.get("lr_reduction_epochs")
    record["lr_reduction_epochs"] = ",".join(map(str, reduced_epochs)) if isinstance(reduced_epochs, list) else None
    counts = cfg.get("diagnostic_split_counts") or {}
    for split in ("train", "val"):
        size = counts.get(split) if isinstance(counts, dict) else {}
        for field in ("images", "objects", "classes"):
            record[f"{split}_{field}"] = size.get(field) if isinstance(size, dict) else None
    times = [row["diagnostic_seconds"] for row in epochs.values()
             if "diagnostic_seconds" in row and row["diagnostic_seconds"] >= 0]
    record["post_training_diagnostic_seconds_total"] = post_total
    record["post_training_diagnostic_times_logged"] = len(post_times) if is_yolo and (folder / "diagnostic_metrics.csv").is_file() else None
    record["train_eval_every"] = cfg.get("train_eval_every")
    record["diagnostic_times_logged"] = len(times)
    record["diagnostic_seconds_total"] = sum(times) if times else None
    record["diagnostic_seconds_mean"] = sum(times) / len(times) if times else None
    timing, timed_epochs = read_timing(folder, metrics, notes)
    for key, value in timing.items():
        if key != "diagnostic_seconds_total" or value is not None:
            record[key] = value
    record.update(freeze_metadata(cfg, metrics, folder, notes) if is_yolo else dict.fromkeys(FREEZE_FIELDS))
    record.update(augmentation_metadata(cfg) if is_yolo else dict.fromkeys(AUGMENTATION_FIELDS))
    freeze_epochs = read_freeze_history(folder, notes) if is_yolo else {}
    record["note"] = " · ".join(notes)
    displayed = {epoch: dict(row) for epoch, row in epochs.items()}
    for epoch, row in freeze_epochs.items():
        displayed.setdefault(epoch, {}).update(row)
    for epoch, row in timed_epochs.items():
        displayed.setdefault(epoch, {}).update(row)
    displayed = dict(sorted(displayed.items()))
    record["chart"] = draw(record, displayed, losses, out) if displayed else ""
    return record


def show(value):
    if value is None or value == "":
        return "기록 없음"
    if isinstance(value, float):
        return f"{value:.4f}"
    return html.escape(str(value))


def format_learning_rate(value):
    """작은 학습률이 소수 네 자리에서 0으로 보이지 않도록 유효 숫자로 표시한다."""
    value = number(value)
    return f"{value:.8g}" if value is not None and value >= 0 else "기록 없음"


def write_html(records, out):
    page = ["""<!doctype html>
<html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>알약 검출 학습 기록</title><style>
*{box-sizing:border-box}body{max-width:1160px;margin:40px auto;padding:0 20px;background:#fff;color:#18242a;font:16px/1.6 system-ui,sans-serif}
h1,h2,h3{line-height:1.3}h2{margin:2.1rem 0 .6rem}h3{margin:0}.scroll{overflow:auto}
table{width:100%;border-collapse:collapse;text-align:right;font-variant-numeric:tabular-nums}
td,th{padding:.45rem .6rem;border-bottom:1px solid #dce4e7;white-space:nowrap}
th{background:#edf5f1}td:first-child,th:first-child{text-align:left}
a{color:#126b58}article{border-top:1px solid #ccd7d8;padding:1.5rem 0}
article p{margin:.4rem 0}.path{font-size:.85rem;color:#50616a;overflow-wrap:anywhere}img{max-width:100%;height:auto}
</style><body><main><h1>알약 검출 학습 기록</h1>
<p>한 행은 한 번의 학습입니다. 실행 이름을 누르면 에포크(학습 사진 전체를 한 번 사용하는 단위)별 그래프를 볼 수 있습니다.
곡선의 최고·마지막은 에포크별 검증 mAP50–95입니다. 팀 mAP는 저장된 모델을 팀 코드로 다시 채점한 결과입니다.
Precision과 Recall은 저장된 최고 가중치에 대응하는 기록입니다. YOLO는 선택된 에포크의 Ultralytics 검증값,
Faster R-CNN은 팀 평가값을 표시합니다. 두 모델은 P/R 계산 방식이 다르므로 아래 실행별 계산 방식을 함께 확인하세요.</p>
<div class="scroll"><table><thead><tr><th>실행</th><th>입력 크기</th><th>학습 배치</th><th>기록된 에포크 수</th><th>최고점 에포크</th>
<th>곡선 최고</th><th>곡선 마지막</th><th>팀 mAP50–95</th><th>Precision</th><th>Recall</th>
<th>총시간 / 기록 누적</th><th>에포크 평균(초)</th><th>동결 요청</th><th>해제 에포크</th><th>초기 학습가능(%)</th><th>최종 학습가능(%)</th><th>CUDA peak allocated (MiB)</th></tr></thead><tbody>"""]
    for idx, row in enumerate(records, start=1):
        page.append(f'<tr><td><a href="#run{idx}">{show(row["model"])} · 실행 {idx}</a></td>')
        for field in ("image_size", "batch_used", "epochs_logged", "curve_peak_epoch", "curve_peak_map50_95",
                      "final_logged_map50_95", "team_map50_95", "precision", "recall"):
            page.append(f"<td>{show(row.get(field))}</td>")
        page.append(f"<td>{format_duration(row.get('training_total_seconds'))}</td>"
                    f"<td>{show(row.get('epoch_seconds_mean'))}</td>")
        for field in ("freeze_requested", "freeze_unfreeze_epoch", "freeze_initial_trainable_pct",
                      "freeze_final_trainable_pct", "cuda_train_peak_allocated_mib"):
            page.append(f"<td>{show(row.get(field))}</td>")
        page.append("</tr>")
    page.append("""</tbody></table></div><h2>그래프 읽기</h2>
<p><b>YOLO 공통 클래스 진단.</b> 별도의 공통 클래스 mAP 그래프는 학습 완료 후 각 에포크의 보존된 체크포인트로 학습·검증 전체를 같은 COCO 기준에서 평가한 값입니다. Ultralytics 에포크 검증 및 best 선택과 별개입니다. 이 추가 추론 시간은 학습 시간에 포함하지 않습니다.</p>
<p><b>YOLO의 손실 비교.</b> box_loss(상자 위치), cls_loss(약 종류) 등 기록된 항목마다 파랑은 학습, 주황은 검증입니다.
낮을수록 좋은 값입니다. 파란 선이 여러 에포크 동안 내려갈 때 주황 선이 올라가고 검증 점수까지 계속 떨어지는지 확인하세요.</p>
<p><b>검증 점수 읽기.</b> ‘Validation mAP’ 그래프의 두 곡선은 같은 검증 사진에서 상자 겹침 기준을 다르게 적용한 점수입니다.
초록 선은 mAP50–95이며 별은 가장 먼저 기록한 최고점입니다. 전체 기간과 후반 확대를 함께 볼 수 있습니다.
YOLO의 에포크별 점수는 Ultralytics가 계산합니다. 요약 표의 팀 점수는 저장된 모델을 팀 코드로 채점한 값입니다.</p>
<p><b>P/R 계산 방식.</b> 현재 YOLO는 약 종류별 평균 F1(정밀도와 재현율을 함께 반영한 점수) 곡선을 부드럽게 한 뒤 가장 높은 지점을 사용합니다.
현재 Faster R-CNN 팀 평가는 실제 예측 신뢰도 후보 중 약 종류별 평균 F1이 가장 높은 기준을 사용합니다.
두 방식 모두 상자 겹침 기준 IoU 0.50을 사용하지만 기준점을 고르는 세부 계산은 다릅니다.
저장된 값이 없으면 ‘기록 없음’으로 표시하며, 구버전의 계산 방식도 기록이 있는 범위에서만 표시합니다.</p>
<p><b>학습률 그래프.</b> 학습률은 가중치를 수정하는 크기를 조절하는 값입니다.
‘Learning rate used in each epoch’는 해당 에포크에 실제 사용한 값을 표시합니다.
검증 후 정한 다음 학습률은 다음 에포크부터 적용되며, 마지막 에포크 뒤에는 실제 사용되지 않을 수 있습니다.</p>
<p><b>이미지 증강.</b> 실행별 증강 초기 설정과 혼합 증강 종료 예정/관측 에포크를 표시합니다. 0은 해당 변형 OFF, 미기록은 알 수 없음입니다.
혼합 증강 종료는 Trainer의 변환 트리에서 해당 확률이 0인지 관측한 것이며 모든 이미지의 실제 증강 횟수를 뜻하지 않습니다.
가로×세로 배치 크기는 데이터셋의 목표 크기이고 multi_scale을 켠 경우 실제 모델 입력은 달라질 수 있습니다.</p>
<p><b>동결 실험.</b> 동결 요청은 최상위 블록 번호/개수입니다. 학습 가능 비율은 실제 학습 모델의 전체 파라미터 원소 개수 중 requires_grad=True인 비율입니다.
사용자 동결과 DFL 등 프레임워크 자체 동결은 구분합니다. 보라색 세로 점선은 실제 완료된 동결 해제 에포크입니다.
CUDA peak allocated/reserved는 PyTorch 메모리 할당자의 학습 단계 최대치(MiB)로 검증·추론·준비 및 다른 프로세스는 포함하지 않습니다.
CPU/MPS 또는 구버전의 미기록을 0으로 표시하지 않습니다. 동일 데이터·분할·초기 가중치·시드·학습 설정에서 비교하세요.</p>
<p><b>시간 읽기.</b> 학습 총시간(진행 중이면 기록된 누적 시간)은 첫 에포크 시작부터 마지막 기록 에포크의 검증·가중치 저장까지입니다.
학습 준비와 종료 후 최고 가중치 재평가·제출 CSV·보고서 생성은 제외합니다. 전체 에포크 시간은 학습·검증·추가 진단·저장 등을 포함하며,
전체 학습 시간에는 에포크 사이 처리도 포함됩니다. 이전 실험의 새 시간 기록이 없으면 ‘기록 없음’으로 표시합니다.</p>
<h2>실행별 기록</h2>""")
    for idx, row in enumerate(records, start=1):
        page.append(f'<article id="run{idx}"><h3>{show(row["model"])} · 실행 {idx}</h3>'
                    f'<p class="path">{show(row["run"])}</p>'
                    f'<p>에포크 점수 출처 {show(row["source"])} · 기록 마지막 에포크 {show(row["last_logged_epoch"])}'
                    f' · 저장된 최고 가중치의 에포크 {show(row["saved_best_epoch"])}</p>'
                    f'<p>설정 에포크 {show(row["epochs_requested"])} · 요청 배치 {show(row["batch_requested"])}'
                    f' · 실제 학습 배치 {show(row["batch_used"])} · seed {show(row["seed"])}'
                    f' · 분할 식별값 {show(row["split"])}</p>'
                    f'<p>팀 mAP50–95 {show(row["team_map50_95"])} · 팀 mAP50 {show(row["team_map50"])}</p>'
                    f'<p>Precision {show(row.get("precision"))} · Recall {show(row.get("recall"))}</p>'
                    f'<p>P/R 계산 방식: {show(row.get("pr_method"))}</p>')
        if row["source"].startswith("YOLO"):
            if row.get("augmentation_mode") is not None:
                page.append(f'<p>증강 모드 {show(row["augmentation_mode"])} · Albumentations {show(row.get("aug_albumentations_mode"))}</p>')
            if row.get("freeze_mode") is None:
                page.append("<p>동결 설정: 기록 없음 (구버전; 동결하지 않았다고 추정하지 않음).</p>")
            else:
                mode = {"none": "사용자 동결 없음", "fixed": "고정 동결", "scheduled": "동결 후 해제"}.get(row["freeze_mode"], row["freeze_mode"])
                page.append(f'<p><b>동결 실험: {show(mode)}</b> · 요청 {show(row["freeze_requested"])} · '
                            f'블록 {show(row["freeze_requested_blocks"] or "없음")} · 상태 {show(row["freeze_status"])}</p>')
                if row["freeze_unfreeze_after"] is not None:
                    page.append(f'<p>초기 동결 {show(row["freeze_unfreeze_after"])}에폭 · 실제 해제 에포크 '
                                f'{show(row["freeze_unfreeze_epoch"] if row["freeze_unfreeze_epoch"] is not None else "해제 기록 없음")}</p>')
                page.append(f'<p>전체 파라미터 {show(row["freeze_total_parameters"])} · 초기 사용자 동결 '
                            f'{show(row["freeze_initial_user_frozen_parameters"])} · 초기 기타 동결 {show(row["freeze_initial_other_frozen_parameters"])}</p>')
                for prefix, label in (("initial", "초기"), ("final", "최종 완료 에포크"), ("best", "best.pt 선택 에포크")):
                    page.append(f'<p>{label}: 학습 가능 {show(row[f"freeze_{prefix}_trainable_parameters"])} · '
                                f'동결 {show(row[f"freeze_{prefix}_frozen_parameters"])} · 학습 가능 비율 '
                                f'{show(row[f"freeze_{prefix}_trainable_pct"])}%</p>')
                page.append(f'<p>CUDA 학습 peak allocated {show(row["cuda_train_peak_allocated_mib"])} MiB · '
                            f'reserved {show(row["cuda_train_peak_reserved_mib"])} MiB</p>')
        if row.get("pr_conf_threshold") is not None:
            page.append(f'<p>P/R 측정에 사용한 신뢰도 기준: {show(row["pr_conf_threshold"])}</p>')
        if row.get("lr_scheduler") is not None:
            scheduler = {"plateau": "검증 점수 정체 시 학습률 감소", "none": "학습률 감소 사용 안 함"}.get(
                row["lr_scheduler"], row["lr_scheduler"]
            )
            page.append(f'<p>학습률 조절: {show(scheduler)} · 초기 학습률 {format_learning_rate(row.get("initial_lr"))}</p>'
                        f'<p>마지막 에포크에서 사용한 학습률 {format_learning_rate(row.get("last_epoch_lr_used"))} · '
                        f'그 검증 후 정한 다음 학습률 {format_learning_rate(row.get("final_next_lr"))}</p>'
                        f'<p>최고 가중치 에포크에서 사용한 학습률 {format_learning_rate(row.get("best_epoch_lr_used"))} · '
                        f'감소 횟수 {show(row.get("lr_reduction_count"))}</p>')
            if row.get("lr_reduction_epochs"):
                page.append(f'<p>학습률을 낮추기로 정한 검증 종료 에포크: {show(row["lr_reduction_epochs"])}</p>')
            elif row.get("lr_reduction_count") == 0:
                page.append('<p>학습률을 낮추기로 정한 검증 종료 에포크: 없음</p>')
        total = row.get("training_total_seconds")
        if total is not None:
            state = {"running": "진행 중 기록", "completed": "학습 종료"}.get(row.get("timing_status"), "상태 기록 없음")
            time_title = "학습 총시간" if row.get("timing_status") == "completed" else "기록된 누적 시간"
            page.append(f'<p><b>{time_title} {format_duration(total)}</b> ({total:.1f}초) · '
                        f'시간 기록 {show(row.get("epochs_completed"))}에포크 · {state}</p>'
                        f'<p>에포크 평균 {show(row.get("epoch_seconds_mean"))}초 · '
                        f'최소 {show(row.get("epoch_seconds_min"))}초 · 최대 {show(row.get("epoch_seconds_max"))}초</p>'
                        f'<p>학습 단계 합계 {format_duration(row.get("train_seconds_total"))} · '
                        f'검증 단계 합계 {format_duration(row.get("validation_seconds_total"))} · '
                        f'추가 진단 합계 {format_duration(row.get("diagnostic_seconds_total"))}</p>')
            if row.get("timing_scope"):
                page.append(f'<p>{show(row["timing_scope"])}</p>')
        else:
            page.append('<p>에포크별 시간과 같은 범위의 전체 학습 시간: 기록 없음</p>')
        if row.get("legacy_train_time_sec") is not None:
            page.append(f'<p>기존 범위의 시간(train_time_sec): {format_duration(row["legacy_train_time_sec"])} '
                        f'({row["legacy_train_time_sec"]:.1f}초). 저장 당시 코드의 측정 범위이며 위의 새 시간과 구분합니다.</p>')
        if row["note"]:
            page.append(f'<p>{show(row["note"])}</p>')
        if row["source"].startswith("YOLO") and row.get("post_training_diagnostic_times_logged") is not None:
            page.append(f'<p>동일 체크포인트 공통 클래스 mAP 측정: {row["paired_map_epochs"]}회 · 간격 {show(row["train_eval_every"])} · 학습 후 진단 총시간 {format_duration(row["post_training_diagnostic_seconds_total"])} (학습시간 제외)</p>')
            ids = row.get("common_category_ids")
            if ids:
                page.append(f'<details><summary>공통 약 종류 {len(ids.split(","))}종</summary><p>원본 category_id {show(ids.replace(",", ", "))}</p></details>')
        if row["source"].startswith("Faster"):
            page.append(f'<p>학습 중 평균 손실을 기록한 에포크 {row["train_loss_epochs"]}개 · '
                        f'공통 약 종류의 점수를 양쪽에서 측정한 에포크 {row["paired_map_epochs"]}개 · '
                        f'종료 가중치로 손실을 양쪽에서 측정한 에포크 {row["paired_loss_epochs"]}개</p>')
            if row["train_images"] is not None or row["val_images"] is not None:
                for split, title in (("train", "학습"), ("val", "검증")):
                    page.append(f'<p>{title} 사진 {show(row[f"{split}_images"])}장 · '
                                f'전체 정답 {show(row[f"{split}_objects"])}개 · '
                                f'전체 약 종류 {show(row[f"{split}_classes"])}종</p>')
            if row["diagnostic_times_logged"]:
                page.append(f'<p>실제 추가 측정 시간 합계 {row["diagnostic_seconds_total"]:.1f}초 · '
                            f'측정한 {row["diagnostic_times_logged"]}회 평균 {row["diagnostic_seconds_mean"]:.1f}초</p>')
            ids = row["common_category_ids"]
            if ids:
                page.append(f'<details><summary>점수 비교에 사용한 공통 약 종류 {len(ids.split(","))}종</summary>'
                            f'<p>원본 category_id &nbsp; {show(ids.replace(",", ", "))}</p></details>')
        if row["chart"]:
            payload = base64.b64encode((out / row["chart"]).read_bytes()).decode("ascii")
            page.append(f'<img loading="lazy" alt="{show(row["model"])} 에포크별 학습 기록" '
                        f'src="data:image/png;base64,{payload}">')
        else:
            page.append("<p>그래프를 그릴 수 있는 에포크별 수치가 없습니다.</p>")
        page.append("</article>")
    page.append("</main></body></html>")
    (out / "index.html").write_text("\n".join(page), encoding="utf-8")


def generate_report(root, out):
    """단일 실행 또는 runs 전체의 기록을 읽고 오프라인 HTML의 절대 경로를 반환한다."""
    root, out = Path(root).resolve(), Path(out).resolve()
    if not root.is_dir():
        raise ValueError(f"실행 폴더를 찾지 못했습니다. 경로를 확인하세요. {root}")
    if root == out:
        raise ValueError("보고서 저장 폴더와 실험 기록 폴더에 서로 다른 경로를 사용하세요.")
    out.mkdir(parents=True, exist_ok=False)
    records = []
    for folder in discover(root):
        row = inspect(folder, root, out)
        if row is not None:
            records.append(row)
    if not records:
        raise ValueError(f"실행 기록을 찾지 못했습니다. --runs로 지정한 폴더를 확인하세요. {root}")
    with (out / "summary.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records)
    write_html(records, out)
    print(f"확인한 실행 {len(records)}개 / 그래프가 있는 실행 {sum(bool(r['chart']) for r in records)}개")
    return out / "index.html"


def create_overfit_report(source):
    """기록을 읽을 위치와 보고서를 쓸 위치를 정하고, 프로젝트의 공통 보고서 폴더에 저장한다."""
    from datetime import datetime, timezone

    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent if script_dir.name == "YOLO_TEAM_START" else script_dir
    source = Path(source).expanduser().resolve()
    report_name = source.name + "__" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    destination = project_root / "overfit_report" / report_name
    return generate_report(source, destination)


def find_test_images(test_dir=None, work=None):
    """명시한 경로 또는 대회 원본을 두던 프로젝트·KaggleHub 캐시에서 테스트 폴더를 찾는다."""
    if test_dir is not None:
        root = Path(test_dir).expanduser().resolve()
        candidates = (root / "test_images", root / "sprint_ai_project1_data" / "test_images", root)
        found = next((p for p in candidates if p.is_dir() and any(f.is_file() and f.suffix.lower() == ".png" for f in p.rglob("*"))), None)
        if found is None:
            raise FileNotFoundError(f"테스트 PNG 폴더를 찾지 못했습니다. --test-dir 경로를 확인하세요. {root}")
        return found
    bases = [Path.cwd(), Path(__file__).resolve().parent, Path(__file__).resolve().parent.parent]
    if work is not None:
        bases.extend(Path(work).resolve().parents[:4])
    candidates = []
    for base in bases:
        candidates.extend((base / "test_images", base / "sprint_ai_project1_data" / "test_images",
                           base / "ai-16-object-detection" / "sprint_ai_project1_data" / "test_images"))
    candidates.append(Path.home() / ".cache" / "kagglehub" / "competitions" / "ai-16-object-detection"
                      / "sprint_ai_project1_data" / "test_images")
    found = next((p.resolve() for p in candidates if p.is_dir()), None)
    if found is None:
        raise FileNotFoundError("대회 test_images 폴더를 찾지 못했습니다. --test-dir에 원본 test_images 경로를 지정하세요.")
    return found


def submission_destination(work):
    """기존 제출 및 근거 파일은 덮어쓰지 않는다. 새 학습의 첫 제출만 실행 루트에 저장한다."""
    from datetime import datetime, timezone

    work = Path(work)
    if not any((work / name).exists() for name in ("submission.csv", "submission_info.json", "test.txt", "test_retry.txt", "kaggle_submission.log")):
        return work
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    destination = work / "submission_regenerated" / stamp
    destination.mkdir(parents=True, exist_ok=False)
    return destination


def make_submission(work, test_dir=None, device=None, *, post_nms_iou=USE_SAVED_POST_NMS, tta_hflip=USE_SAVED_TTA_HFLIP):
    """완료한 실행의 best.pt로 테스트 사진을 추론하고 대회 원본 약 ID의 8열 CSV를 저장한다."""
    from collections import defaultdict
    from tempfile import NamedTemporaryFile
    from types import SimpleNamespace
    import torch
    from PIL import Image
    from ultralytics import YOLO

    work = Path(work).expanduser().resolve()
    config = json.loads((work / "config.json").read_text(encoding="utf-8-sig"))
    metrics = json.loads((work / "metrics.json").read_text(encoding="utf-8-sig"))
    if (config.get("experiment_id") and metrics.get("experiment_id")
            and config["experiment_id"] != metrics["experiment_id"]):
        raise ValueError("config.json과 metrics.json의 실행 이름이 다릅니다.")
    best = work / "fit" / "weights" / "best.pt"
    if not best.is_file():
        best = Path(metrics.get("best_weights_path") or best).expanduser()
    if not best.is_file():
        raise FileNotFoundError(f"이 실행의 최고 가중치를 찾지 못했습니다. {best}")
    mapping = json.loads((work / "class_map.json").read_text(encoding="utf-8-sig"))
    raw_ids = {int(index): int(value) for index, value in mapping["yolo_to_original"].items()}
    inverse = {int(value): int(index) for value, index in mapping["original_to_yolo"].items()}
    if (len(raw_ids) != len(mapping["yolo_to_original"]) or len(inverse) != len(mapping["original_to_yolo"])
            or not raw_ids or set(raw_ids) != set(range(len(raw_ids))) or len(set(raw_ids.values())) != len(raw_ids)
            or {value: index for index, value in raw_ids.items()} != inverse
            or len(raw_ids) != int(config["num_classes"])):
        raise ValueError("저장된 class_map.json의 모델 번호와 원본 알약 번호 대응을 확인하세요.")

    test_dir = find_test_images(test_dir, work)
    rows = []
    for photo in sorted(p for p in test_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".png"):
        if not (photo.stem.isascii() and photo.stem.isdecimal()):
            raise ValueError(f"대회 테스트 파일명은 숫자 image_id여야 합니다. {photo.name}")
        with Image.open(photo) as image:
            width, height = image.size
        rows.append(dict(name=photo.name, path=photo, image_id=int(photo.stem), width=width, height=height))
    if len(rows) != 842:
        raise ValueError(f"이번 대회의 test_images는 842장입니다. 현재 {len(rows)}장을 찾았습니다. {test_dir}")
    if len({row["image_id"] for row in rows}) != len(rows):
        raise ValueError("서로 같은 image_id를 쓰는 테스트 파일이 있습니다.")
    rows.sort(key=lambda row: row["image_id"])
    args = SimpleNamespace(image_size=int(config["image_size"]),
                           batch_size=int(metrics.get("train_batch_size") or config["batch_size"]),
                           max_detections=int(config.get("max_detections", 100)),
                           post_nms_iou=resolve_post_nms(post_nms_iou, config),
                           tta_hflip=resolve_tta_hflip(tta_hflip, config),
                           unsharp_mask=normalize_unsharp_config(config.get("unsharp_mask")))
    confidence = float(config.get("conf_threshold", 0.001))
    if min(args.image_size, args.batch_size, args.max_detections) < 1 or not 0 <= confidence < 1:
        raise ValueError("실행 설정의 크기·배치·최대 탐지 수·신뢰도 값을 확인하세요.")
    selected_device = select_device(device or "auto", torch)
    detector = YOLO(str(best))
    if detector.task != "detect":
        raise ValueError("객체 검출용 최고 가중치가 필요합니다.")
    model_names = detector.names
    pairs = enumerate(model_names) if isinstance(model_names, list) else model_names.items()
    if {int(index): int(value) for index, value in pairs} != raw_ids:
        raise ValueError("최고 가중치 내부의 약 번호와 이번 실행에 저장한 class_map.json이 다릅니다.")

    if post_nms_iou is USE_SAVED_POST_NMS and "post_nms_iou" not in config:
        print("구버전 NMS 설정 미기록: 추가 NMS off로 추론 (과거 CSV와 동일하다는 보장은 없음)", flush=True)
    destination = submission_destination(work)
    unsharp_note = (f"ON(r={args.unsharp_mask['radius']}, p={args.unsharp_mask['percent']}%, t={args.unsharp_mask['threshold']})"
                    if args.unsharp_mask["enabled"] else "off")
    print(f"제출 전처리/후처리 | Unsharp {unsharp_note} | 좌우 반전 TTA {'ON' if args.tta_hflip else 'off'} | "
          f"추가 NMS {args.post_nms_iou if args.post_nms_iou is not None else 'off'} | 저장 {destination}", flush=True)

    def infer(selected_rows, threshold, filename):
        # predict는 실제 파일의 이름을 반환한다. 서로 다른 링크가 같은 이름을 가리키는 경우도 나눠 처리한다.
        by_name = defaultdict(list)
        for row in selected_rows:
            by_name[row["path"].resolve().name].append(row)
        predictions = {}
        for index in range(max(map(len, by_name.values()), default=0)):
            group = [items[index] for items in by_name.values() if index < len(items)]
            result = predict(detector, group, destination / filename, args, selected_device, threshold)
            expected = {row["path"].resolve().name for row in group}
            if set(result) != expected:
                raise ValueError("테스트 추론 결과의 사진 목록이 요청한 목록과 다릅니다.")
            for row in group:
                predictions[row["name"]] = result[row["path"].resolve().name]
        return predictions

    print(f"테스트 {len(rows)}장 추론 | 최고 에포크 {metrics.get('best_epoch')} | {best}", flush=True)
    predictions = infer(rows, confidence, "test.txt")
    missing = [row for row in rows if not predictions[row["name"]]]
    if missing:
        retry = infer(missing, 0.0, "test_retry.txt")
        for row in missing:
            objects = retry[row["name"]]
            if objects:
                predictions[row["name"]] = [max(objects, key=lambda item: item[1])]
    empty = [row["name"] for row in rows if not predictions[row["name"]]]
    if empty:
        raise ValueError(f"신뢰도 0으로 다시 추론해도 알약을 찾지 못한 사진 {len(empty)}장. 예시 {empty[:5]}")

    csv_rows = []
    for row in rows:
        for class_id, score, box in predictions[row["name"]]:
            x1, y1, x2, y2 = box
            if (class_id not in raw_ids or not 0 < score <= 1
                    or not (0 <= x1 < x2 <= row["width"] and 0 <= y1 < y2 <= row["height"])):
                raise ValueError(f"예측의 원본 픽셀 좌표·클래스·신뢰도 오류. {row['name']}")
            csv_rows.append([len(csv_rows) + 1, row["image_id"], raw_ids[class_id], *xywh(box), score])
    path = destination / "submission.csv"
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=destination,
                                prefix=".submission-", suffix=".tmp", delete=False) as file:
            temporary = Path(file.name)
            writer = csv.writer(file)
            writer.writerow(["annotation_id", "image_id", "category_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h", "score"])
            writer.writerows(csv_rows)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    with best.open("rb") as file:
        weight_hash = hashlib.file_digest(file, "sha256").hexdigest()
    save_json(destination / "submission_info.json", dict(best_weights_path=str(best.resolve()), best_weights_sha256=weight_hash,
               source_run=str(work), dataset_id=config.get("dataset_id"), split_id=config.get("split_id"),
               post_nms_source=("explicit" if post_nms_iou is not USE_SAVED_POST_NMS else
                                "saved_config" if "post_nms_iou" in config else "legacy_default_off"),
               tta_hflip=args.tta_hflip,
               tta_hflip_source=("explicit" if tta_hflip is not USE_SAVED_TTA_HFLIP else
                                 "saved_config" if "tta_hflip" in config else "legacy_default_off"),
               unsharp_mask=args.unsharp_mask,
              best_epoch=metrics.get("best_epoch"), test_dir=str(test_dir), num_test_images=len(rows),
              num_predictions=len(csv_rows), conf_threshold=confidence, max_detections=args.max_detections,
              post_nms_iou=args.post_nms_iou,
              fallback_images=len(missing), image_size=args.image_size, batch_size=args.batch_size,
              device=selected_device, class_map_path=str(work / "class_map.json")))
    print(f"제출 CSV 저장 | 사진 {len(rows)}장 / 예측 {len(csv_rows)}개 | {path}", flush=True)
    return path


def select_best_validation_run(runs_root, names, audit):
    """현재 데이터/분할과 호환되는 저장된 YOLO 실행만 비교한다. 테스트 점수는 읽어도 선택에 쓰지 않는다."""
    runs_root = Path(runs_root).expanduser().resolve()
    if not runs_root.is_dir():
        raise FileNotFoundError(f"실험 결과 폴더가 없습니다: {runs_root} (--out 확인)")
    candidates = []
    skipped = Counter()
    # 기존 비교표와 같은 모델/실행 폴더 구조. 중복 경로는 한 번만 읽는다.
    metric_paths = {p.resolve() for pattern in ("metrics.json", "*/metrics.json", "*/*/metrics.json")
                    for p in runs_root.glob(pattern) if p.is_file()}
    for path in sorted(metric_paths):
        folder = path.parent
        try:
            config = json.loads((folder / "config.json").read_text(encoding="utf-8-sig"))
            metrics = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(config, dict) or not isinstance(metrics, dict):
                raise ValueError("설정/점수 형식 오류")
            model = config.get("model_name")
            if not isinstance(model, str) or not model or (config.get("runner") != "pill_yolo_team" and model not in DETECTION_MODELS):
                skipped["YOLO 아님"] += 1
                continue
            if config.get("experiment_id") and metrics.get("experiment_id") and config["experiment_id"] != metrics["experiment_id"]:
                raise ValueError("실행 이름 불일치")
            recorded_ids = {key: [entry[key] for entry in (config, metrics) if entry.get(key)]
                            for key in ("dataset_id", "split_id")}
            if any(not values or any(value != audit[key] for value in values)
                   for key, values in recorded_ids.items()):
                skipped["데이터/분할 불일치 또는 기록 없음"] += 1
                continue
            score75 = number(metrics.get("map75_95"))
            score50_95 = number(metrics.get("map50_95"))
            score = score75 if (score75 is not None and 0 <= score75 <= 1) else score50_95
            if score is None or not 0 <= score <= 1:
                raise ValueError("유효한 팀 검증 mAP75–95 / mAP50–95 없음")
            if metrics.get("num_eval_images") != audit["splits"]["val"]["images"]:
                raise ValueError("검증 사진 수 불일치")
            if config.get("num_classes") != len(names):
                raise ValueError("클래스 수 불일치")
            mapping = json.loads((folder / "class_map.json").read_text(encoding="utf-8-sig"))
            if {int(k): str(v) for k, v in mapping["yolo_to_original"].items()} != names:
                raise ValueError("약 번호표 불일치")
            best = folder / "fit" / "weights" / "best.pt"
            if not best.is_file():
                best = Path(metrics.get("best_weights_path") or best).expanduser()
            if not best.is_file() or best.suffix.lower() != ".pt":
                skipped["최고 가중치 없음"] += 1
                continue
            candidates.append((score, folder, model, best))
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
            skipped["실행 기록 불완전"] += 1
            print(f"자동 선택 제외: {folder} ({error})", file=sys.stderr)
    if not candidates:
        raise ValueError(f"현재 데이터와 일치하는 YOLO 최고 가중치가 없습니다: {runs_root} | 제외 {dict(skipped)}. "
                         "--dataset-dir, --split-csv, --out 또는 실행폴더를 확인하세요.")
    # 동점은 경로 정렬 순서로 결정해 같은 자료에서 항상 같은 실행을 선택한다.
    candidates.sort(key=lambda item: (-item[0], str(item[1])))
    score, folder, model, best = candidates[0]
    print(f"자동 선택 | 호환 YOLO 실험 {len(candidates)}개 | {model} | 저장 검증 mAP75–95(우선) {score:.6f}", flush=True)
    print(f"실행폴더: {folder}\n가중치: {best.resolve()}", flush=True)
    if skipped:
        print(f"자동 선택 제외: {dict(skipped)}", flush=True)
    return folder


def validate_saved_post_nms(work, dataset_dir=None, split_csv=None, device=None, *,
                            post_nms_iou=USE_SAVED_POST_NMS, tta_hflip=USE_SAVED_TTA_HFLIP,
                            runs_root=Path("runs_combined")):
    """기존 모델로 검증 사진만 한 번 추론해 추가 NMS 전/후 점수를 비교하고 별도 JSON에 저장한다."""
    from collections import defaultdict
    from datetime import datetime, timezone
    from types import SimpleNamespace
    import torch
    from ultralytics import YOLO

    bundle = None
    if work is None:
        dataset_dir = Path(dataset_dir or "datasets").expanduser().resolve()
        bundle = inspect_bundle(dataset_dir, split_csv)
        names, audit, _ = bundle
        work = select_best_validation_run(runs_root, names, audit)
    work = Path(work).expanduser().resolve()
    config = json.loads((work / "config.json").read_text(encoding="utf-8-sig"))
    metrics = json.loads((work / "metrics.json").read_text(encoding="utf-8-sig"))
    if (config.get("experiment_id") and metrics.get("experiment_id")
            and config["experiment_id"] != metrics["experiment_id"]):
        raise ValueError("config.json과 metrics.json의 실행 이름이 다릅니다.")
    threshold = resolve_post_nms(post_nms_iou, config)
    if threshold is None:
        print("추가 NMS off: 동일 예측 비교입니다. 실제 NMS 실험은 --post-nms-iou 0.90 등을 지정하세요.", flush=True)
    best = work / "fit" / "weights" / "best.pt"
    if not best.is_file():
        best = Path(metrics.get("best_weights_path") or best).expanduser()
    if not best.is_file():
        raise FileNotFoundError(f"최고 가중치가 없습니다: {best}")
    if dataset_dir is None:
        saved_root = config.get("dataset_root")
        dataset_dir = Path(saved_root) if saved_root and Path(saved_root).is_dir() else Path("datasets")
    root = Path(dataset_dir).expanduser().resolve()
    names, audit, rows = bundle if bundle is not None else inspect_bundle(root, split_csv)
    # 학습 당시와 동일한 데이터/분할인지 확인. 이전 설정과 다르면 검증 점수를 혼용하지 않는다.
    for key in ("dataset_id", "split_id"):
        stored = [entry[key] for entry in (config, metrics) if entry.get(key)]
        if not stored or any(value != audit[key] for value in stored):
            raise ValueError(f"학습 당시 {key}와 현재 데이터가 다르거나 기록이 없습니다. --dataset-dir 및 --split-csv 확인 필요")
    if not rows:
        raise ValueError("검증 사진이 없습니다.")
    if config.get("num_classes") != len(names):
        raise ValueError("저장된 클래스 수와 현재 데이터가 다릅니다.")
    mapping = json.loads((work / "class_map.json").read_text(encoding="utf-8-sig"))
    if {int(k): str(v) for k, v in mapping["yolo_to_original"].items()} != names:
        raise ValueError("학습 당시 약 번호표와 현재 번호표가 다릅니다.")
    # 최종 팀 검증의 기존 predict 설정을 보존. 이전 코드와 동일하게 config 배치 사용.
    resolved_tta = resolve_tta_hflip(tta_hflip, config)
    args = SimpleNamespace(image_size=int(config["image_size"]), batch_size=int(config["batch_size"]),
                           max_detections=int(config.get("max_detections", 100)), post_nms_iou=None,
                           tta_hflip=resolved_tta,
                           unsharp_mask=normalize_unsharp_config(config.get("unsharp_mask")))
    confidence = float(config.get("conf_threshold", 0.001))
    if min(args.image_size, args.batch_size, args.max_detections) < 1 or not 0 <= confidence < 1:
        raise ValueError("저장된 추론 설정이 유효하지 않습니다.")
    selected_device = select_device(device or "auto", torch)
    detector = YOLO(str(best))
    if detector.task != "detect":
        raise ValueError("객체 검출용 최고 가중치가 필요합니다.")
    pairs = enumerate(detector.names) if isinstance(detector.names, list) else detector.names.items()
    if {int(index): str(value) for index, value in pairs} != names:
        raise ValueError("가중치 내부의 약 번호표와 현재 번호표가 다릅니다.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    destination = work / "post_nms_validation" / stamp
    if destination.resolve().is_relative_to(root):
        raise ValueError("검증 결과를 데이터셋 안에 저장할 수 없습니다.")
    destination.mkdir(parents=True, exist_ok=False)
    physical_names = defaultdict(list)
    for row in rows:
        physical_names[row["path"].resolve().name].append(row)
    baseline = {}
    print(f"검증 전용 | 사진 {len(rows)}장 | {best}", flush=True)
    for index in range(max(map(len, physical_names.values()))):
        group = [entries[index] for entries in physical_names.values() if index < len(entries)]
        found = predict(detector, group, destination / f"val_{index + 1}.txt", args, selected_device, confidence)
        if set(found) != {row["path"].resolve().name for row in group}:
            raise ValueError("검증 추론 결과의 사진 목록이 요청한 목록과 다릅니다.")
        for row in group:
            baseline[row["name"]] = found[row["path"].resolve().name]
    del detector
    # 두 실험이 같은 최초 예측을 쓰므로 추가 NMS만 비교한다. 정답으로 후처리하지 않는다.
    filtered = {name: class_agnostic_post_nms(objects, threshold) for name, objects in baseline.items()}
    before, after = score_combined(rows, baseline, names), score_combined(rows, filtered, names)
    count_before, count_after = sum(map(len, baseline.values())), sum(map(len, filtered.values()))
    delta = {key: after[key] - before[key] for key in before}
    result = dict(weights=str(best), best_epoch=metrics.get("best_epoch"), dataset_id=audit["dataset_id"],
                  split_id=audit["split_id"], num_eval_images=len(rows), device=selected_device,
                  image_size=args.image_size, batch_size=args.batch_size, max_detections=args.max_detections,
                  conf_threshold=confidence, post_nms_iou=threshold, before=before, after=after, delta=delta,
                  num_predictions_before=count_before, num_predictions_after=count_after,
                  removed=count_before-count_after)
    path = destination / "comparison.json"
    save_json(path, result)
    print(f"추가 NMS {threshold if threshold is not None else 'off'} | 예측 {count_before} → {count_after}개 | 제거 {count_before-count_after}개")
    print("지표             기존        추가 NMS 적용     차이")
    for key, title in (("map50", "mAP50"), ("map50_95", "mAP50–95"), ("map75_95", "mAP75–95")):
        print(f"{title:<12} {before[key]:.6f}    {after[key]:.6f}       {delta[key]:+.6f}")
    print(f"검증 비교 저장: {path}", flush=True)
    return path


def main():
    from datetime import datetime, timezone

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-dir", type=Path, help="새 images, labels, data.yaml, class_map.json, 분할 CSV가 있는 폴더")
    parser.add_argument("--test-dir", type=Path, help="대회 test_images 폴더. 생략하면 프로젝트와 KaggleHub 캐시에서 탐색")
    parser.add_argument("--split-csv", type=Path, help="새 묶음의 분할 CSV를 직접 지정")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compare", nargs="?", type=Path, const=True, metavar="결과폴더",
                      help="실험별 mAP·Precision·Recall·설정을 출력하고 comparison.csv에 저장 (기본 runs_combined)")
    mode.add_argument("--make-submission", type=Path, metavar="실행폴더",
                      help="완료된 실행의 best.pt로 test_images를 추론해 submission.csv 생성")
    mode.add_argument("--validate-post-nms", nargs="?", const=True, type=Path, metavar="실행폴더",
                      help="저장된 best.pt로 검증 데이터만 추론하여 추가 NMS 전후 mAP 비교. 실행폴더 생략 시 --out에서 최고 YOLO 자동 선택 (재학습/테스트 추론 없음)")
    mode.add_argument("--report", type=Path, nargs="?", const=True, metavar="실행폴더",
                      help="지정한 기록을 읽어 프로젝트 루트의 overfit_report/<대상 이름>__<생성 시각>/index.html 생성. 생략하면 --out 폴더 전체")
    mode.add_argument("--audit-only", action="store_true", help="실제 이미지·라벨·분할·약 번호를 검사하고 종료")
    mode.add_argument("--list-layers", action="store_true", help="가중치 모델의 실제 블록 번호·파라미터 수 출력 (데이터셋 불필요, 학습 없음)")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--model", type=parse_model_name, default=None, help="팀 YOLO 모델 이름. 기본 yolo26m")
    selection.add_argument("--weights", type=Path, help="직접 준비한 Ultralytics 검출용 .pt")
    parser.add_argument("--epochs", type=int, default=100)
    freeze_group = parser.add_mutually_exclusive_group()
    freeze_group.add_argument("--freeze", type=freeze_argument, default=0, metavar="N|i,j,...",
                              help="앞 N개 블록 또는 쉼표로 지정한 블록 동결 (기본 0)")
    freeze_group.add_argument("--freeze-layers", type=int, nargs="+", metavar="INDEX",
                              help="지정한 번호의 블록만 동결. 예: --freeze-layers 0 3 5 (한 개도 가능)")
    parser.add_argument("--unfreeze-after", type=int, metavar="N",
                        help="처음 N에폭 동안 지정 블록 동결, N+1에폭 시작에 해제 (기본 해제하지 않음)")
    parser.add_argument("--train-eval-every", type=int, default=0, metavar="N",
                        help="공통 클래스 train/val mAP 진단: 첫·실제 마지막 및 N의 배수; 학습 후 평가 (기본 0=끄기, 예: 5=켜기)")
    parser.add_argument("--patience", type=int, default=20,
                        help="검증 성능 개선이 없는 에포크의 조기 종료 대기 횟수 (기본 20, 0이면 비활성화)")
    add_image_size_options(parser, default=1280)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", "--num-workers", type=int, default=2)
    parser.add_argument("--device", default="auto")
    post_nms = parser.add_mutually_exclusive_group()
    post_nms.add_argument("--post-nms-iou", type=post_nms_argument, metavar="IOU",
                          help="예측 상자 간 추가 클래스 비구분 NMS 기준 (기본 off, 저장된 실행 설정이 있으면 해당 값)")
    post_nms.add_argument("--no-post-nms", dest="post_nms_iou", action="store_const", const=None,
                          help="추가 NMS만 비활성화. YOLO 자체 후처리는 유지")
    parser.set_defaults(post_nms_iou=USE_SAVED_POST_NMS)

    tta_group = parser.add_mutually_exclusive_group()
    tta_group.add_argument("--tta-hflip", dest="tta_hflip", action="store_const", const=True,
                           help="최종 검증·제출 추론에서 원본 + 좌우 반전(HFlip) 예측 상자를 신뢰도 가중 평균(WBF)해 1~3px 위치 오차 감소")
    tta_group.add_argument("--no-tta-hflip", dest="tta_hflip", action="store_const", const=False,
                           help="좌우 반전 TTA 명시적 비활성화")
    parser.set_defaults(tta_hflip=USE_SAVED_TTA_HFLIP)

    precision_group = parser.add_argument_group("정밀 박스 회귀·최적화·타겟 클래스 오버샘플링 옵션")
    precision_group.add_argument("--box-loss", type=lambda v: positive_float_argument("--box-loss", v), default=None,
                                 metavar="GAIN", help="박스 IoU 손실 가중치 (Ultralytics 기본 7.5, 정밀 위치 강화 시 10.0~12.0 권장)")
    precision_group.add_argument("--dfl-loss", type=lambda v: positive_float_argument("--dfl-loss", v), default=None,
                                 metavar="GAIN", help="DFL 경계 분포 손실 가중치 (Ultralytics 기본 1.5, 정밀 경계 강화 시 2.0~2.5 권장)")
    precision_group.add_argument("--cls-loss", type=lambda v: positive_float_argument("--cls-loss", v), default=None,
                                 metavar="GAIN", help="분류 손실 가중치 (Ultralytics 기본 0.5)")
    precision_group.add_argument("--optimizer", type=parse_optimizer_name, default="auto",
                                 help=f"옵티마이저 선택 ({', '.join(SUPPORTED_OPTIMIZERS)}; 기본 auto)")
    precision_group.add_argument("--lr0", type=lambda v: positive_float_argument("--lr0", v), default=None,
                                 metavar="LR", help="초기 학습률 직접 지정 (예: 2단계 미세 파인튜닝 시 0.0001~0.0003)")
    precision_group.add_argument("--lrf", type=lambda v: positive_float_argument("--lrf", v), default=None,
                                 metavar="RATIO", help="최종 학습률 비율 lr0*lrf (Ultralytics 기본 0.01)")
    precision_group.add_argument("--cos-lr", action="store_true",
                                 help="Cosine 학습률 스케줄러 활성화 (후반부 미세 위치 수렴에 유리)")
    precision_group.add_argument("--warmup-epochs", type=lambda v: nonnegative_float_argument("--warmup-epochs", v),
                                 default=None, metavar="EPOCHS", help="워밍업 에포크 수 (2단계 파인튜닝 시 1.0 이하 권장)")
    precision_group.add_argument("--best-metric", choices=("map75_95", "map50_95"), default="map75_95",
                                 help="매 에포크 best.pt 저장 및 조기 종료(EarlyStopping) 판정 기준 (기본: 대회 공식 지표인 map75_95)")
    precision_group.add_argument("--focus-classes", type=parse_focus_classes, default=None, metavar="ID,ID,...",
                                 help="오버샘플링할 원본 약 번호(category_id) 목록 (예: 41149,33009,13004,5002)")
    precision_group.add_argument("--focus-repeat", type=int, default=2, metavar="N",
                                 help="--focus-classes 지정 시 해당 클래스가 포함된 train 사진의 반복 배수 (기본 2)")
    precision_group.add_argument("--unsharp", action="store_true",
                                 help="원본 색상을 유지하면서 알약 외곽선·각인 경계를 선명하게 강화하는 Unsharp Masking 활성화 (학습·검증·테스트 추론 일괄 적용)")
    precision_group.add_argument("--unsharp-radius", type=lambda v: positive_float_argument("--unsharp-radius", v),
                                 default=DEFAULT_UNSHARP_RADIUS, metavar="R",
                                 help=f"Unsharp Masking 블러 반경 픽셀 (기본 {DEFAULT_UNSHARP_RADIUS})")
    precision_group.add_argument("--unsharp-percent", type=int, default=DEFAULT_UNSHARP_PERCENT, metavar="PCT",
                                 help=f"Unsharp Masking 선명화 강도 %% (기본 {DEFAULT_UNSHARP_PERCENT})")
    precision_group.add_argument("--unsharp-threshold", type=int, default=DEFAULT_UNSHARP_THRESHOLD, metavar="THR",
                                 help=f"배경 미세 노이즈 증폭 방지를 위한 최소 밝기 차 임계값 (기본 {DEFAULT_UNSHARP_THRESHOLD})")

    parser.add_argument("--model-tag", type=str, default=None, metavar="NAME",
                        help="--weights 파인튜닝 시 결과 폴더/비교표에 표시할 모델 별칭 (예: yolo26s_stage2)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("runs_combined"), help="확장 데이터 전용 결과 상위 폴더")
    args = parser.parse_args()
    if args.focus_classes is not None and args.focus_repeat < 2:
        parser.error("--focus-classes 사용 시 --focus-repeat는 2 이상의 정수여야 합니다.")
    if args.unsharp_percent <= 0 or args.unsharp_threshold < 0:
        parser.error("--unsharp-percent는 양의 정수, --unsharp-threshold는 0 이상의 정수여야 합니다.")
    args.unsharp_mask = normalize_unsharp_config(dict(
        enabled=bool(args.unsharp),
        radius=args.unsharp_radius,
        percent=args.unsharp_percent,
        threshold=args.unsharp_threshold,
    ))
    if args.lrf is not None and args.lrf > 1.0:
        parser.error("--lrf는 0 초과 1 이하 비율이어야 합니다.")
    if args.optimizer == "auto" and args.lr0 is not None:
        print("안내: Ultralytics에서 optimizer='auto'는 사용자 lr0를 무시할 수 있으므로 --lr0 지정에 맞춰 optimizer='AdamW'로 자동 전환합니다.", flush=True)
        args.optimizer = "AdamW"
    if args.freeze_layers is not None:
        if any(i < 0 for i in args.freeze_layers) or len(set(args.freeze_layers)) != len(args.freeze_layers):
            parser.error("--freeze-layers는 중복 없는 0 이상의 블록 번호입니다.")
        args.freeze = sorted(args.freeze_layers)
    if args.unfreeze_after is not None:
        if not args.freeze or not 1 <= args.unfreeze_after < args.epochs:
            parser.error("--unfreeze-after는 동결 설정과 함께 1 이상, --epochs 미만이어야 합니다.")
    if args.list_layers:
        try:
            list_model_layers(args)
        except (OSError, ValueError, ImportError, RuntimeError) as error:
            parser.exit(2, f"레이어 구조 확인 실패: {error}\n")
        return
    if (args.freeze or args.unfreeze_after is not None) and (
            args.compare is not None or args.make_submission is not None or args.validate_post_nms is not None
            or args.report is not None or args.audit_only):
        parser.error("동결 옵션은 학습 또는 --list-layers에서만 사용합니다.")
    if args.compare is not None:
        results_dir = args.out if args.compare is True else args.compare
        show_comparison(results_dir.expanduser())
        return
    if args.make_submission is not None:
        try:
            make_submission(args.make_submission, args.test_dir, args.device,
                            post_nms_iou=args.post_nms_iou, tta_hflip=args.tta_hflip)
        except (OSError, ValueError, KeyError, TypeError, ImportError, RuntimeError) as error:
            parser.exit(2, f"제출 CSV 생성 실패 — {error}\n")
        return
    if args.validate_post_nms is not None:
        try:
            work = None if args.validate_post_nms is True else args.validate_post_nms
            validate_saved_post_nms(work, args.dataset_dir, args.split_csv,
                                    args.device, post_nms_iou=args.post_nms_iou,
                                    tta_hflip=args.tta_hflip, runs_root=args.out)
        except (OSError, ValueError, KeyError, TypeError, ImportError, RuntimeError) as error:
            parser.exit(2, f"추가 NMS 검증 실패 — {error}\n")
        return
    if args.report is not None:
        root = args.out if args.report is True else args.report
        try:
            report_path = create_overfit_report(root)
        except (OSError, ValueError, ImportError, RuntimeError) as error:
            parser.exit(2, f"그래프 생성 실패 — {error}\n")
        print(f"과적합 점검 그래프 {report_path}", flush=True)
        return
    if args.dataset_dir is None:
        parser.error("학습 또는 --audit-only에는 --dataset-dir가 필요합니다.")
    root, out = args.dataset_dir.expanduser().resolve(), args.out.expanduser().resolve()
    if min(args.epochs, args.batch_size) < 1 or args.workers < 0:
        parser.error("epochs, image-size, batch-size는 양수, workers는 0 이상이어야 합니다.")
    if args.train_eval_every < 0:
        parser.error("--train-eval-every는 0 이상의 정수여야 합니다.")
    if args.patience < 0:
        parser.error("--patience는 0 이상의 정수여야 합니다 (0이면 조기 종료 비활성화).")
    try:
        validate_augmentation_options(args)
    except ValueError as error:
        parser.error(str(error))
    if out == root or out.is_relative_to(root):
        parser.error("결과 폴더는 이번 입력 데이터 폴더 밖에 지정하세요.")
    try:
        # 진단을 끄거나 audit-only이면 기존 검증 정답 반환 계약 사용.
        use_diagnostics = bool(args.train_eval_every and not args.audit_only)
        names, audit, loaded = inspect_bundle(root, args.split_csv, include_train=use_diagnostics)
        photo_rows = loaded if use_diagnostics else {"val": loaded}
        val_rows = photo_rows["val"]
        dimensions = (tuple(map(int, size.split("x"))) for part in audit["splits"].values() for size in part["sizes"])
        resolve_image_size(args, dimensions)
    except (KeyError, OSError, ValueError) as error:
        parser.exit(2, f"데이터 점검 실패: {error}\n")
    for split in ("train", "val"):
        part = audit["splits"][split]
        print(f"{split} | 사진 {part['images']}장 / 라벨 {part['labels']}파일 / 고유 정답 {part['objects']}개 / "
              f"정답에 등장한 종류 {part['classes']}종 / 그룹 {part['groups']}개 / 빈 라벨 {part['empty_labels']}개 / "
              f"중복 라벨 행 {part['duplicate_label_rows']}개 / 원본 크기 {part['sizes']}", flush=True)
    print(f"번호표 {len(names)}종 | 분할 {audit['split_id'][:12]} | 데이터 {audit['dataset_id'][:12]}", flush=True)
    if args.audit_only:
        return
    import shutil
    from time import perf_counter
    from importlib.metadata import version
    import torch
    from ultralytics import YOLO

    if not all(audit["splits"][split]["objects"] for split in ("train", "val")):
        parser.error("학습과 검증 양쪽에 정답 객체가 있어야 학습·채점을 완료할 수 있습니다.")
    if args.weights:
        weights = args.weights.expanduser().resolve()
        if not weights.is_file() or weights.suffix.lower() != ".pt":
            parser.error("--weights에는 실제 검출 가중치 .pt 파일을 지정하세요.")
        with weights.open("rb") as file:
            weight_id = hashlib.file_digest(file, "sha256").hexdigest()
        if args.model_tag:
            clean_tag = re.sub(r"[^A-Za-z0-9._-]+", "_", args.model_tag.strip()).strip("_")
            if not clean_tag:
                parser.error("--model-tag에는 영문/숫자/밑줄/하이픈으로 구성된 이름을 지정하세요.")
            model_name = clean_tag
        else:
            model_name = "local_" + weights.stem + "_" + weight_id[:8]
        weights = str(weights)
    else:
        model_name = args.model or "yolo26m"
        weights = model_name + ".pt"
    device = select_device(args.device, torch)
    run_id = model_name + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    work = out / model_name / run_id
    work.mkdir(parents=True)
    save_json(work / "dataset_audit.json", audit)
    for source, dest in ((audit["split_csv_path"], "dataset_split.csv"), (audit["class_map_path"], "class_map.json"),
                         (audit["yaml_path"], "data.source.yaml")):
        shutil.copyfile(source, work / dest)
    try:
        local_yaml, focus_summary = local_training_yaml(
            root, work, names,
            focus_category_ids=args.focus_classes,
            focus_repeat=args.focus_repeat if args.focus_classes else 1,
            unsharp_cfg=args.unsharp_mask,
        )
    except (OSError, ValueError) as error:
        parser.exit(2, f"학습 YAML/전처리 구성 실패: {error}\n")
    if focus_summary["focus_enabled"]:
        print(f"타겟 클래스 오버샘플링 | 대상 {len(focus_summary['focus_category_ids'])}종 × {focus_summary['focus_repeat']}배 | "
              f"매칭 train 사진 {focus_summary['matched_train_images']}장 (+{focus_summary['added_train_image_copies']}장 추가 → "
              f"총 {focus_summary['effective_train_images']}장)", flush=True)
    config = dict(runner="pill_yolo_team", entrypoint="pill_yolo_combined_precision", dataset_mode="combined", experiment_id=run_id, model_name=model_name, dataset_root=str(root),
                  dataset_id=audit["dataset_id"], split_id=audit["split_id"], seed=args.seed, epochs=args.epochs,
                  image_size=args.image_size, image_size_mode=args.image_size_mode, rect=args.rect,
                  geometry_augment=args.geometry_augment,
                  batch_size=args.batch_size, device=device, weights=weights, patience=args.patience,
                  focus_oversampling=focus_summary,
                  unsharp_mask=args.unsharp_mask,
                  framework_version={p: version(p) for p in ("ultralytics","torch","torchvision","pycocotools")})
    config["diagnostic_split_counts"] = {
        split: {key: counts[key] for key in ("images", "objects", "classes")}
        for split, counts in audit["splits"].items()
    }
    common_classes = sorted(set(audit["splits"]["train"]["class_objects"]) & set(audit["splits"]["val"]["class_objects"]))
    config.update(train_eval_every=args.train_eval_every,
                  common_class_ids=common_classes,
                  common_category_ids=[int(names[cid]) for cid in common_classes],
                  diagnostic_mode="post_training_saved_checkpoint" if use_diagnostics else "disabled")
    if use_diagnostics and not common_classes:
        use_diagnostics = False
        config["diagnostic_mode"] = "unavailable_no_common_classes"
        print("학습·검증 공통 클래스가 없어 추가 진단만 생략합니다.", file=sys.stderr, flush=True)
    args.conf_threshold, args.max_detections = 0.001, 100
    args.post_nms_iou = resolve_post_nms(args.post_nms_iou)
    args.tta_hflip = resolve_tta_hflip(args.tta_hflip)
    loss_overrides = {k: v for k, v in (("box", args.box_loss), ("dfl", args.dfl_loss), ("cls", args.cls_loss)) if v is not None}
    optim_overrides = {k: v for k, v in (("lr0", args.lr0), ("lrf", args.lrf), ("warmup_epochs", args.warmup_epochs)) if v is not None}
    if args.cos_lr:
        optim_overrides["cos_lr"] = True
    config.update(optimizer=args.optimizer, learning_rate=args.lr0, lrf=args.lrf, cos_lr=bool(args.cos_lr),
                  warmup_epochs=args.warmup_epochs, loss_weights=loss_overrides or None,
                  best_metric=args.best_metric,
                  conf_threshold=args.conf_threshold, max_detections=args.max_detections,
                  workers=args.workers, num_classes=len(names),
                  post_nms_iou=args.post_nms_iou, tta_hflip=args.tta_hflip)
    if args.image_size_mode == "original":
        config["original_sizes_wh"] = args.original_sizes_wh
    save_json(work / "config.json", config)
    model = YOLO(weights)
    if model.task != "detect":
        raise ValueError("객체 검출 가중치가 필요합니다.")
    try:
        freeze_indices = requested_freeze_indices(model.model, args.freeze)
    except ValueError as error:
        parser.exit(2, f"동결 설정 오류: {error}\n")
    freeze_tracker = FreezeTracker(work, args.freeze, freeze_indices, args.unfreeze_after)
    config.update(freeze_tracker.plan())
    save_json(work / "config.json", config)
    best_epoch = None
    latest_val_map75_95 = None
    best_val_map75_95 = None
    epoch_map75_95_log = []

    def extract_validator_map75_95(validator):
        """Ultralytics DetectionValidator의 all_ap(N_classes x 10 IoU thresholds: 0.50..0.95)에서 mAP75–95(인덱스 5..9 평균)를 직접 추출한다."""
        box_metric = getattr(getattr(validator, "metrics", None), "box", None)
        all_ap = getattr(box_metric, "all_ap", None)
        if all_ap is None:
            return None
        try:
            # numpy array 또는 tensor (shape: [num_valid_classes, 10])
            sub = all_ap[:, 5:]
            if hasattr(sub, "numel"):
                return float(sub.mean().item()) if sub.numel() > 0 else None
            return float(sub.mean()) if getattr(sub, "size", 0) > 0 else None
        except (IndexError, TypeError, ValueError):
            return None

    def capture_val_map75_95(validator):
        nonlocal latest_val_map75_95
        if not getattr(validator, "training", False):
            return
        val75 = extract_validator_map75_95(validator)
        if val75 is not None and math.isfinite(val75):
            latest_val_map75_95 = val75

    def apply_map75_95_fitness(trainer):
        """on_fit_epoch_end의 첫 번째 콜백으로 실행되어 trainer.fitness를 mAP75–95로 교체한다.
        이후 실행되는 Ultralytics 기본 save_model 및 EarlyStopping이 자동으로 mAP75–95 기준으로 best.pt와 조기 종료를 결정한다.
        """
        nonlocal latest_val_map75_95, best_val_map75_95
        ep = int(trainer.epoch) + 1
        if latest_val_map75_95 is None:
            return
        val75 = latest_val_map75_95
        latest_val_map75_95 = None
        epoch_map75_95_log.append((ep, val75))
        if args.best_metric == "map75_95":
            trainer.fitness = val75
            is_new_best = best_val_map75_95 is None or val75 >= best_val_map75_95
            if is_new_best:
                best_val_map75_95 = val75
            print(f"  [mAP75–95 기준 best 판정] epoch {ep} | Ultralytics val mAP75–95 = {val75:.6f}"
                  f"{' ★ 최고점 갱신 (best.pt 저장 예정)' if is_new_best else f' (최고 {best_val_map75_95:.6f})'}", flush=True)

    def remember_best(trainer):
        nonlocal best_epoch
        if trainer.fitness == trainer.best_fitness:
            best_epoch = trainer.epoch + 1

    model.add_callback("on_val_end", capture_val_map75_95)
    # 기본 콜백들보다 앞서 fitness를 교체하도록 리스트 맨 앞에 삽입하되, 없으면 add_callback 사용
    if "on_fit_epoch_end" in model.callbacks and isinstance(model.callbacks["on_fit_epoch_end"], list):
        model.callbacks["on_fit_epoch_end"].insert(0, apply_map75_95_fitness)
    else:
        model.add_callback("on_fit_epoch_end", apply_map75_95_fitness)
    model.add_callback("on_model_save", remember_best)
    snapshots = DiagnosticSnapshots(work, args.train_eval_every if use_diagnostics else 0)
    if use_diagnostics:
        model.add_callback("on_model_save", snapshots.on_model_save)
    options = dict(data=str(local_yaml), epochs=args.epochs, batch=args.batch_size, val=True, patience=args.patience,
                   imgsz=args.image_size, workers=args.workers, device=device, seed=args.seed,
                   optimizer=args.optimizer, conf=args.conf_threshold, max_det=args.max_detections,
                   project=str(work), name="fit", plots=args.plots, freeze=args.freeze,
                   **loss_overrides, **optim_overrides)
    if loss_overrides or optim_overrides or args.optimizer != "auto":
        print(f"정밀 회귀·최적화 설정 | optimizer={args.optimizer} | loss={loss_overrides or '기본값'} | "
              f"lr/sched={optim_overrides or '기본값'} | 최종 추론 TTA(HFlip)={'ON' if args.tta_hflip else 'OFF'}", flush=True)
    try:
        apply_training_geometry(args, model, options, work)
    except (ValueError, ImportError) as error:
        parser.exit(2, f"증강 설정 오류: {error}\n")
    timer = EpochTimer(work)
    timer.attach(model)
    freeze_tracker.attach(model)
    print(f"동결 요청 | {args.freeze} | 실제 선택 블록 {freeze_indices} | 해제 시점 "
          f"{args.unfreeze_after+1 if args.unfreeze_after is not None else '없음'} | "
          f"best.pt 선택 기준: {args.best_metric}", flush=True)
    print(f"확장 데이터 실험: {work}", flush=True)
    started = perf_counter()
    model.train(**options)
    seconds = perf_counter() - started
    timing = timer.finish()
    try:
        freeze_metrics = freeze_tracker.finish(best_epoch, timing["epochs_completed"])
    except (OSError, ValueError) as error:
        # 동결 기록 최종 저장만 실패한 경우에도 기존 best 평가·제출 결과를 보존한다.
        freeze_metrics = freeze_tracker.metadata()
        freeze_metrics["freeze_status"] = "recording_error"
        print(f"동결 기록 최종 저장 실패 (학습·최종 평가·제출 유지): {error}", file=sys.stderr, flush=True)
    actual_batch = getattr(model.trainer, "batch_size", args.batch_size)
    best = Path(model.trainer.best)
    snapshots.ensure_final(Path(model.trainer.last), timing["epochs_completed"])
    if not best.is_file():
        raise FileNotFoundError(f"학습 후 best.pt를 찾지 못했습니다: {best}")
    # 추론에 재사용하지 않을 학습 모델 참조를 먼저 해제한다.
    del model
    # 팀 predict는 심볼릭 링크를 해석한 파일명으로 반환한다. 데이터 묶음의 원래 이름에 다시 연결한다.
    from collections import defaultdict
    physical_names = defaultdict(list)
    for row in val_rows:
        physical_names[row["path"].resolve().name].append(row)
    predictions = {}
    detector = YOLO(str(best))
    for index in range(max(map(len, physical_names.values()))):
        batch_rows = [entries[index] for entries in physical_names.values() if index < len(entries)]
        manifest = work / ("val.txt" if index == 0 else f"val_{index + 1}.txt")
        found = predict(detector, batch_rows, manifest, args, device, args.conf_threshold)
        for row in batch_rows:
            predictions[row["name"]] = found[row["path"].resolve().name]
    scores = score_combined(val_rows, predictions, names)
    raw_scores_without_tta = None
    if args.tta_hflip:
        # TTA가 실제로 검증 점수를 올렸는지 즉시 비교할 수 있도록 TTA OFF 점수도 함께 측정해 기록한다.
        from types import SimpleNamespace
        no_tta_args = SimpleNamespace(**{**vars(args), "tta_hflip": False})
        raw_preds = {}
        for index in range(max(map(len, physical_names.values()))):
            batch_rows = [entries[index] for entries in physical_names.values() if index < len(entries)]
            manifest = work / ("val_notta.txt" if index == 0 else f"val_notta_{index + 1}.txt")
            found_raw = predict(detector, batch_rows, manifest, no_tta_args, device, args.conf_threshold)
            for row in batch_rows:
                raw_preds[row["name"]] = found_raw[row["path"].resolve().name]
        raw_scores_without_tta = score_combined(val_rows, raw_preds, names)
        print(f"HFlip TTA 검증 비교 | TTA OFF mAP50–95 {raw_scores_without_tta['map50_95']:.6f} (mAP75–95 {raw_scores_without_tta['map75_95']:.6f}) "
              f"→ TTA ON mAP50–95 {scores['map50_95']:.6f} (mAP75–95 {scores['map75_95']:.6f}) | "
              f"변화 ΔmAP50–95 {scores['map50_95'] - raw_scores_without_tta['map50_95']:+.6f}, "
              f"ΔmAP75–95 {scores['map75_95'] - raw_scores_without_tta['map75_95']:+.6f}", flush=True)
    try:
        cache_path = save_validation_predictions(work, predictions, names, audit, args, device, best)
    except (OSError, ValueError, KeyError, TypeError) as error:
        cache_path = None
        print(f"검증 예측 JSON 저장 실패 (팀 평가 결과 유지): {error}", file=sys.stderr, flush=True)
    del detector
    metrics = dict(**scores, experiment_id=run_id, dataset_id=audit["dataset_id"], split_id=audit["split_id"],
                   source="combined validation, team COCO bbox evaluator", num_eval_images=len(val_rows),
                   validation_predictions_path=str(cache_path) if cache_path is not None else None,
                   post_nms_iou=args.post_nms_iou, tta_hflip=args.tta_hflip,
                   unsharp_mask=args.unsharp_mask,
                   best_metric=args.best_metric, ultralytics_best_val_map75_95=best_val_map75_95,
                   scores_without_tta=raw_scores_without_tta,
                   num_val_classes=audit["splits"]["val"]["classes"], num_classes=len(names),
                   train_batch_size=actual_batch, best_epoch=best_epoch, best_weights_path=str(best),
                   train_time_sec=seconds, official_score=None)
    # 기존 train_time_sec(model.train 전체 호출)와 새 에포크 구간 시간은 별도 필드로 보존한다.
    metrics.update(timing)
    metrics.update(freeze_metrics)
    if not use_diagnostics:
        metrics["post_training_diagnostic_status"] = config["diagnostic_mode"]
    precision, recall = best_validation_pr(metrics, work / "fit" / "results.csv")
    metrics.update(ultralytics_precision=precision, ultralytics_recall=recall,
                   pr_source="Ultralytics validation, fit/results.csv at best_epoch")
    save_json(work / "metrics.json", metrics)
    print(f"확장 검증 {len(val_rows)}장 | 팀 mAP50–95 {scores['map50_95']:.4f} | 팀 mAP75–95 {scores['map75_95']:.4f} | "
          f"TTA(HFlip) {'ON' if args.tta_hflip else 'OFF'} | "
          f"Ultralytics Precision {show(precision)} / Recall {show(recall)} | {best}", flush=True)
    if not use_diagnostics:
        try:
            report_path = create_overfit_report(work)
        except (ImportError, OSError, ValueError, RuntimeError) as error:
            print(f"그래프 생성 실패 ({error}). 에포크 기록은 {work / 'fit' / 'results.csv'}에 있습니다.", file=sys.stderr)
        else:
            print(f"과적합 점검 그래프 {report_path}", flush=True)
    try:
        make_submission(work, args.test_dir, device, tta_hflip=args.tta_hflip)
    except (OSError, ValueError, KeyError, TypeError, ImportError, RuntimeError) as error:
        print(f"제출 CSV 생성 실패 — {error}\n"
              f"저장된 가중치로 다시 생성할 실행 폴더 {work}\n"
              "--make-submission 실행폴더 --test-dir 테스트사진폴더 옵션으로 실행하세요.", file=sys.stderr)
    if use_diagnostics:
        # 마지막 검증/제출과 별개이며, 학습 시간을 덮어쓰지 않는다.
        try:
            from types import SimpleNamespace
            diagnostic_args = SimpleNamespace(**vars(args))
            diagnostic_args.batch_size = int(actual_batch)
            diagnostic = run_common_diagnostics(work, snapshots, photo_rows, names, common_classes,
                                                diagnostic_args, device, YOLO, timing["epochs_completed"])
            metrics.update(post_training_diagnostic_status=diagnostic["status"],
                           post_training_diagnostic_seconds_total=diagnostic["seconds"],
                           post_training_diagnostic_epochs=diagnostic["epochs"])
            save_json(work / "metrics.json", metrics)
        except (OSError, ValueError, KeyError, TypeError, ImportError, RuntimeError) as error:
            print(f"공통 클래스 추가 진단 실패 (학습·최종 검증·제출 결과 유지): {error}", file=sys.stderr)
    if use_diagnostics:
        try:
            report_path = create_overfit_report(work)
        except (ImportError, OSError, ValueError, RuntimeError) as error:
            print(f"그래프 생성 실패 ({error}). 에포크 기록은 {work / 'fit' / 'results.csv'}에 있습니다.", file=sys.stderr)
        else:
            print(f"과적합 점검 그래프 {report_path}", flush=True)


if __name__ == "__main__":
    main()
