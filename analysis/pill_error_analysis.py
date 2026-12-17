#!/usr/bin/env python3
"""알약 검증 데이터 전용 다중 모델 오류 분석기 (Python 3.10+).
프로젝트 루트에서 .venv/bin/python pill_error_analysis.py 실행.
기존 학습 코드/데이터/체크포인트/제출 파일을 수정하지 않는다.
--help, --list-models, --self-test로 사용법과 검사를 확인한다.
보고서 생성 후 HTML·시각화 이미지·연결된 CSV/JSON을 ZIP으로 묶는다.
정밀 분석: 원본 픽셀 경계 오차, IoU별 COCO AP/매칭, 클래스·크기·방향·모델 쌍 비교,
손실 없는 PNG 확대, 진단용 가상 위치 교정(실제 제출/예측 수정 없음).
--use-cached-predictions는 선택한 실행의 validation_predictions.json을 검증하여 GPU 추론 없이 사용한다.
--all-runs는 같은 모델 이름의 여러 실험도 각각 비교한다. --precision-top 60은 확대 이미지 수만 제한한다.
--zip-report는 기존 보고서만 압축하며, --refresh-report는 모델 비교표 갱신 후 압축한다 (재추론 없음).
"""
import argparse
import csv
import gc
import hashlib
import html
import importlib.util
import io
import json
import math
import os
import sys
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff", ".mpo"}
ARCHITECTURE = "fasterrcnn_mobilenet_v3_large_fpn"
SCHEMA = 1

# 기존 팀 Faster R-CNN 코드의 데이터 검증/모델 복원 로직을 재사용하여
# 별도 파일 한 개만으로 실행할 수 있도록 포함한다.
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

def inspect_bundle(root, split_csv=None):
    """원본을 수정하지 않고 입력 묶음을 확인한다. 번호표, 검사 결과, 학습·검증 사진별 픽셀 좌표 정답을 반환한다."""
    from PIL import Image

    root = Path(root).expanduser().resolve()
    names = combined_class_names(root)
    split_csv, rows = read_combined_split(root, split_csv)
    splits, sample_hashes, matched, image_hashes = {}, [], set(), {}
    photo_rows = {"train": [], "val": []}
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
            if "test_images" in {part.lower() for part in image.resolve().parts}:
                raise ValueError(f"제출용 test_images를 가리키는 링크는 분석할 수 없습니다: {image}")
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
            xyxy = [[max(0., cx - w/2)*img_w, max(0., cy - h/2)*img_h,
                     min(1., cx + w/2)*img_w, min(1., cy + h/2)*img_h]
                    for _, cx, cy, w, h in boxes]
            if any(left >= right or top >= bottom for left, top, right, bottom in xyxy):
                raise ValueError(f"사진 안에 영역이 없는 정답 상자가 있습니다: {label_dir / label}")
            photo_rows[split].append(dict(name=image.name, path=image, width=img_w, height=img_h,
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
    return names, audit, photo_rows

def keep_original_size(transform):
    """학습과 추론 모두 사진과 상자 좌표를 원본 크기로 유지하고 배치 패딩은 Torchvision에 맡긴다."""
    from torchvision.models.detection.transform import GeneralizedRCNNTransform

    class OriginalSizeTransform(GeneralizedRCNNTransform):
        def resize(self, image, target=None):
            return image, target

    return OriginalSizeTransform(transform.min_size, transform.max_size, transform.image_mean,
                                 transform.image_std, size_divisible=transform.size_divisible)

def load_submission_model(settings, num_classes, weights_path):
    """저장된 state_dict와 같은 검출기를 만들며 사전학습 가중치를 다시 다운로드하지 않는다."""
    import torch
    from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
    from torchvision.ops.misc import FrozenBatchNorm2d

    model = fasterrcnn_mobilenet_v3_large_fpn(
        weights=None, weights_backbone=None, num_classes=num_classes + 1,
        min_size=settings["resize_limit"], max_size=settings["resize_limit"],
        box_score_thresh=settings["conf_threshold"], box_detections_per_img=settings["max_detections"])

    def restore_frozen_norm(module):
        # 학습 때 weights=DEFAULT가 사용한 FrozenBatchNorm2d를 그대로 복원한다.
        # weights=None으로 만든 기본 BatchNorm2d와는 저장 항목·동작이 다르다.
        for name, child in list(module.named_children()):
            if isinstance(child, torch.nn.BatchNorm2d):
                setattr(module, name, FrozenBatchNorm2d(child.num_features, eps=1e-5))
            else:
                restore_frozen_norm(child)

    restore_frozen_norm(model)
    model.load_state_dict(torch.load(weights_path, map_location="cpu", weights_only=True), strict=True)
    if settings["image_size_mode"] == "original":
        model.transform = keep_original_size(model.transform)
    model.eval()
    return model

# ── 모델 선택과 데이터 출처 검증 ─────────────────────────────────────
def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def digest_file(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() if hasattr(hashlib, "file_digest") else _digest_chunks(f)


def _digest_chunks(f):
    h = hashlib.sha256()
    for block in iter(lambda: f.read(1024 * 1024), b""):
        h.update(block)
    return h.hexdigest()


def validate_provenance(records, audit, allow_unverified=False):
    """학습 당시 데이터와 현재 데이터의 식별값을 비교. 알려진 불일치는 예외 없이 중단."""
    missing = []
    for key in ("dataset_id", "split_id"):
        values = {record.get(key) for record in records if record.get(key) is not None}
        if values and values != {audit[key]}:
            raise ValueError(f"{key} 불일치: 모델 {values} / 현재 {audit[key]}")
        if not values:
            missing.append(key)
    if missing and not allow_unverified:
        raise ValueError(f"학습 당시 {' / '.join(missing)} 기록 없음. 동일 검증 분할인지 확인할 수 없습니다. "
                         "확인 후에만 --allow-unverified 사용 가능.")
    return not missing


def saved_family(cfg):
    if cfg.get("architecture") == ARCHITECTURE or cfg.get("model_name") == "faster_rcnn":
        return "faster_rcnn"
    if cfg.get("runner") == "pill_yolo_team" or str(cfg.get("model_name", "")).lower().startswith(("yolo", "local_")):
        return "yolo"
    return None


def default_weight(run, cfg, metrics):
    family = saved_family(cfg)
    if family == "faster_rcnn":
        path = run / "best_faster_rcnn.pt"
    elif family == "yolo":
        path = run / "fit" / "weights" / "best.pt"
    else:
        raise ValueError("지원되는 저장 형식이 아닙니다. --adapter 또는 --predictions 사용.")
    if not path.is_file():
        raise FileNotFoundError(f"최고 가중치 없음: {path}")
    return path.resolve()


def run_records(run):
    cfg = read_json(run / "config.json") if (run / "config.json").is_file() else {}
    met = read_json(run / "metrics.json") if (run / "metrics.json").is_file() else {}
    if not isinstance(cfg, dict) or not isinstance(met, dict):
        raise ValueError("config.json, metrics.json은 JSON 객체여야 합니다.")
    if cfg.get("experiment_id") and met.get("experiment_id") and cfg["experiment_id"] != met["experiment_id"]:
        raise ValueError("config.json과 metrics.json의 실행 ID 불일치")
    return cfg, met


def find_run(path):
    # .pt 파일을 직접 넣어도 같은 실행의 config.json을 찾아 복원한다.
    for directory in (path.parent, *list(path.parents)[1:5]):
        if (directory / "config.json").is_file():
            return directory
    return None


def saved_score(metrics, metric_key="map75_95"):
    value = metrics.get(metric_key)
    return float(value) if type(value) in (int, float) and 0 <= value <= 1 else None


def discover_runs(roots, audit):
    results, seen, skipped = [], set(), []
    for root in roots:
        if not root.is_dir():
            continue
        for location, dirs, files in os.walk(root):
            dirs[:] = sorted(d for d in dirs if d not in {"yolo_data", "images", "labels", "weights", "overfit_report", "error_analysis"})
            if "config.json" not in files:
                continue
            run = Path(location).resolve()
            dirs.clear()
            if run in seen:
                continue
            seen.add(run)
            try:
                cfg, met = run_records(run)
                family = saved_family(cfg)
                if family is None:
                    continue
                validate_provenance([cfg, met], audit)
                score = saved_score(met, "map75_95")  # 팀 공식 모델 선택·정렬 기준
                if score is None:
                    raise ValueError("완료된 팀 검증 mAP75–95 기록 없음")
                weight = default_weight(run, cfg, met)
                results.append(dict(run=run, weight=weight, cfg=cfg, metrics=met, family=family,
                                    name=str(cfg.get("model_name", family)), score=score))
            except (OSError, ValueError, TypeError, KeyError) as e:
                skipped.append(f"{run}: {e}")
    results.sort(key=lambda item: (-item["score"], str(item["run"])))
    return results, skipped


def parse_named(text, require_alias=False):
    if "=" in text:
        name, path = text.split("=", 1)
        if not name.strip() or not path.strip():
            raise ValueError(f"이름=경로 형식 확인: {text}")
        return name.strip(), Path(path).expanduser().resolve()
    if require_alias:
        raise ValueError(f"이름=경로 형식이 필요합니다: {text}")
    return None, Path(text).expanduser().resolve()


def class_map_for_run(run, family, names):
    expected = {i: int(value) for i, value in names.items()}
    if family == "faster_rcnn":
        values = read_json(run / "classes.json")
        if not isinstance(values, list) or any(type(x.get("class_id")) is not int or type(x.get("category_id")) is not int for x in values):
            raise ValueError("Faster R-CNN classes.json 형식 오류")
        mapping = {item["class_id"]: item["category_id"] for item in values}
        if len(mapping) != len(values):
            raise ValueError("classes.json에 중복 class_id가 있음")
    else:
        values = read_json(run / "class_map.json")
        mapping = {int(k): int(v) for k, v in values["yolo_to_original"].items()}
        inverse = {int(k): int(v) for k, v in values["original_to_yolo"].items()}
        if len(mapping) != len(values["yolo_to_original"]) or len(inverse) != len(values["original_to_yolo"]) or inverse != {v: k for k, v in mapping.items()}:
            raise ValueError("저장된 YOLO 양방향 클래스 번호표가 서로 다릅니다.")
    if mapping != expected:
        raise ValueError("현재 데이터와 학습 당시 클래스 번호표가 일치하지 않습니다.")
    return mapping


def make_spec(alias, path, adapters, names, audit, args):
    if not path.exists():
        raise FileNotFoundError(f"모델 경로 없음: {path}")
    run = path if path.is_dir() else find_run(path)
    cfg, met = run_records(run) if run is not None else ({}, {})
    family = saved_family(cfg)
    alias = alias or (str(cfg.get("model_name", path.stem)) if path.is_dir() or path.name.startswith("best") else path.stem)
    adapter = adapters.get(alias)
    if adapter:
        family = "adapter"
        weight = path  # 사용자 어댑터가 디렉터리 또는 파일을 처리한다.
    elif path.is_dir():
        weight = default_weight(path, cfg, met)
    else:
        if path.suffix.lower() != ".pt":
            raise ValueError("직접 지원되는 모델은 .pt입니다. 다른 형식에는 --adapter를 지정하세요.")
        weight = path
        family = family or "yolo"  # 메타데이터 없는 것은 Ultralytics detect 가중치만 지원
    if family not in {"yolo", "faster_rcnn", "adapter"}:
        raise ValueError(f"지원하지 않는 모델 구조: {path}")
    verified = validate_provenance([cfg, met], audit, args.allow_unverified)
    if not verified:
        print(f"주의: {alias} 학습 데이터/분할 출처 미확인. 이 모델의 독립적인 검증 성능은 보장되지 않습니다.", flush=True)
    if family == "faster_rcnn":
        if run is None or not cfg or cfg.get("architecture", ARCHITECTURE) != ARCHITECTURE:
            raise ValueError("이 Faster R-CNN은 팀 MobileNetV3-Large FPN 구조와 config.json/classes.json이 필요합니다.")
        mapping = class_map_for_run(run, family, names)
    elif family == "yolo" and run is not None and cfg:
        mapping = class_map_for_run(run, family, names)
    else:
        mapping = {i: int(v) for i, v in names.items()}
    if cfg.get("num_classes") is not None and int(cfg["num_classes"]) != len(names):
        raise ValueError("저장된 모델 클래스 수와 현재 데이터 클래스 수 불일치")
    if met.get("num_eval_images") is not None and int(met["num_eval_images"]) != audit["splits"]["val"]["images"]:
        raise ValueError("저장된 모델의 검증 이미지 수가 현재와 다릅니다.")
    best = False
    if run and family in {"yolo", "faster_rcnn"}:
        try:
            best = weight.resolve() == default_weight(run, cfg, met)
        except (OSError, ValueError):
            pass
    return dict(name=alias, family=family, weight=weight, run=run, cfg=cfg, metrics=met,
                mapping=mapping, verified=verified, adapter=adapter, saved_map=saved_score(met, "map50_95") if best else None)


def choose_specs(args, names, audit):
    adapters = dict(parse_named(x, True) for x in args.adapter)
    if len(adapters) != len(args.adapter):
        raise ValueError("중복 어댑터 이름")
    roots = [Path(x).expanduser().resolve() for x in args.runs_dir] if args.runs_dir else [Path("runs_combined").resolve()]
    candidates, skipped = [], []
    if args.list_models or args.all_models or getattr(args, "all_runs", False) or (not args.model and not args.predictions):
        candidates, skipped = discover_runs(roots, audit)
        for msg in skipped:
            print("제외:", msg, file=sys.stderr)
        if args.list_models:
            print("같은 데이터/분할의 완료 모델 (팀 검증 mAP75–95 기준):")
            for item in candidates:
                print(f"{item['name']:20} {item['score']:.6f} | {item['weight']}")
            if not candidates:
                print("일치하는 완료 실행이 없습니다.")
            return []
    if args.model:
        requested = [parse_named(x) for x in args.model]
    elif getattr(args, "all_runs", False):
        requested = [(item["run"].name, item["run"]) for item in candidates]
        if not requested:
            raise ValueError("호환되는 완료 실험이 없습니다. --runs-dir를 확인하세요.")
    elif args.predictions and not args.all_models:
        requested = []
    else:
        # 기본: 전체 YOLO 중 최고 1개 + Faster R-CNN 최고 1개.
        # --all-models: yolo26n/s/m 등 각 저장 모델 이름별 최고 1개.
        best = {}
        for item in candidates:
            key = (item["family"], item["name"]) if args.all_models else item["family"]
            best.setdefault(key, item)
        requested = [(item["name"], item["run"]) for item in best.values()]
        if not requested:
            raise ValueError("자동 선택할 모델이 없습니다. --model 이름=실행폴더 또는 .pt 경로를 지정하세요.")
    specs = [make_spec(alias, path, adapters, names, audit, args) for alias, path in requested]
    for raw in args.predictions:
        alias, path = parse_named(raw, True)
        specs.append(dict(name=alias, family="predictions", weight=path, run=None, cfg={}, metrics={},
                          verified=None, saved_map=None, adapter=None))
    aliases = [s["name"] for s in specs]
    if len(set(aliases)) != len(aliases):
        raise ValueError("모델 이름이 중복됩니다. --model 이름=경로로 서로 다른 이름을 지정하세요.")
    if set(adapters) - {s["name"] for s in specs if s["family"] == "adapter"}:
        raise ValueError("--adapter 이름은 --model 이름과 정확히 같아야 합니다.")
    if getattr(args, "use_cached_predictions", False):
        specs = [cached_run_spec(spec, audit) if spec["family"] != "predictions" else spec for spec in specs]
    return specs


def cached_run_spec(spec, audit):
    """완료 실험의 best 가중치와 저장 예측 SHA를 검증한다. 캐시가 없으면 추론으로 조용히 전환하지 않는다."""
    if spec["family"] not in {"yolo", "faster_rcnn"} or spec["run"] is None:
        raise ValueError(f"{spec['name']}: 저장 실행의 best.pt 또는 실행 폴더가 필요합니다.")
    best = default_weight(spec["run"], spec["cfg"], spec["metrics"])
    if spec["weight"].resolve() != best:
        raise ValueError(f"{spec['name']}: 캐시는 best 가중치에만 대응합니다.")
    path = spec["run"] / "validation_predictions.json"
    if not path.is_file():
        raise FileNotFoundError(f"저장 예측 없음: {path}. 캐시 옵션을 빼고 재추론하거나 --predictions로 직접 지정하세요.")
    doc = read_json(path)
    if not isinstance(doc, dict) or doc.get("schema_version") != SCHEMA or doc.get("split") != "val":
        raise ValueError(f"{path}: 검증 예측 형식이 다릅니다.")
    validate_provenance([doc], audit)
    if doc.get("training_provenance_verified") is not True:
        raise ValueError(f"{path}: 학습 출처 확인 기록이 없습니다.")
    actual = digest_file(best)
    if doc.get("best_weights_sha256") != actual:
        raise ValueError(f"{path}: 저장 예측과 현재 best 가중치 SHA256 불일치 또는 미기록. 재추론이 필요합니다.")
    return {**spec, "family":"predictions", "source_family":spec["family"], "weight":path,
            "source_weight":str(best), "source_weight_sha256":actual, "cache_sha256":digest_file(path), "source_weight_verified":True}


# ── 추론: 모델별 출력 → 공통 원본 category_id, score, xyxy 형식 ────────
def select_device(requested):
    import torch
    if requested == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" or requested.isdecimal():
        requested = "cuda:" + ("0" if requested == "cuda" else requested)
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA를 사용할 수 없습니다. 기존 가상환경을 확인하세요.")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS를 사용할 수 없습니다.")
    return str(torch.device(requested))


def resolve_analysis_nms(spec, args):
    """검증/라벨 진단 기본 추가 NMS OFF. 저장된 설정 재현은 명시 옵션으로만."""
    if spec["family"] != "yolo":
        return None, "native_only"
    explicit = getattr(args, "post_nms_iou", None)
    saved = getattr(args, "use_saved_post_nms", False)
    cfg = spec["cfg"]
    value = explicit if explicit is not None else cfg.get("post_nms_iou") if saved else None
    if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= 1):
        raise ValueError("추가 NMS IoU는 0 초과 1 이하의 유한한 숫자여야 합니다.")
    return value, ("explicit" if explicit is not None else "saved_config" if saved and "post_nms_iou" in cfg else
                   "legacy_default_off" if saved else "baseline_off")


def apply_analysis_nms(items, threshold):
    if threshold is None:
        return list(items)
    kept = []
    for index in sorted(range(len(items)), key=lambda i: -items[i]["score"]):
        if not any(iou(items[index]["xyxy"], items[j]["xyxy"]) >= threshold for j in kept):
            kept.append(index)
    return [items[i] for i in sorted(kept)]


def add_post_nms_options(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--post-nms-iou", type=float, help="YOLO 최종 예측에만 추가 클래스 비구분 NMS (기본 off)")
    group.add_argument("--use-saved-post-nms", action="store_true", help="YOLO 실행의 저장된 추가 NMS 설정 사용; 미기록은 off")
    group.add_argument("--no-post-nms", action="store_true", help="추가 NMS 없이 진단 (기본). 모델 자체 후처리는 유지")


def inference_settings(spec, args, rows):
    cfg = spec["cfg"]
    size = cfg.get("image_size")
    original = cfg.get("image_size_mode") == "original" or size == "original"
    if size == "original":
        sizes = {max(row["width"], row["height"]) for row in rows}
        if len(sizes) != 1 and spec["family"] == "yolo":
            raise ValueError("YOLO original 모드는 긴 변 크기가 하나여야 합니다.")
        size = max(sizes)
    if size is None:
        size = args.image_size
    if type(size) is not int or size < 1:
        raise ValueError(f"{spec['name']}: 저장된 image_size 없음/오류. 단독 YOLO .pt는 --image-size 지정.")
    batch = args.batch_size if args.batch_size is not None else cfg.get("batch_size", 1)
    max_det = cfg.get("max_detections", 100)
    if type(batch) is not int or batch < 1 or type(max_det) is not int or max_det < 1:
        raise ValueError("batch_size/max_detections는 양의 정수여야 합니다.")
    floor = float(cfg.get("conf_threshold", 0.001))
    if not 0 <= floor < 1 or args.conf < floor:
        raise ValueError(f"{spec['name']}: 분석 conf={args.conf}는 원본 추론 conf={floor} 이상이어야 합니다 (0 ≤ 원본 conf < 1).")
    threshold, policy = resolve_analysis_nms(spec, args)
    return dict(image_size=size, image_size_mode="original" if original else "numeric",
                resize_limit=size, batch_size=batch, max_detections=max_det, conf_threshold=floor,
                post_nms_iou=threshold, post_nms_policy=policy,
                saved_post_nms_iou=cfg.get("post_nms_iou"), saved_post_nms_recorded="post_nms_iou" in cfg)


def obj(category, score, box):
    return dict(category_id=int(category), score=float(score), xyxy=[float(x) for x in box])


def predict_yolo(spec, rows, settings, device, out):
    from ultralytics import YOLO
    detector = YOLO(str(spec["weight"]))
    if detector.task != "detect":
        raise ValueError("YOLO 객체 탐지용 가중치가 필요합니다.")
    model_names = detector.names
    pairs = enumerate(model_names) if isinstance(model_names, list) else model_names.items()
    model_map = {int(i): int(v) for i, v in pairs}
    if model_map != spec["mapping"]:
        raise ValueError("YOLO 가중치 내부 클래스 번호표와 데이터 번호표가 다릅니다.")
    # 학습 코드처럼 manifest와 실제 파일명을 사용한다. 심볼릭 링크의 basename 충돌도 나누어 처리.
    by_name = defaultdict(list)
    for row in rows:
        by_name[row["path"].resolve().name].append(row)
    predictions = {}
    for index in range(max(map(len, by_name.values()), default=0)):
        group = [items[index] for items in by_name.values() if index < len(items)]
        lookup = {row["path"].resolve(): row for row in group}
        manifest = out / f"val_manifest_{index+1}.txt"
        manifest.write_text("".join(f"{row['path'].resolve()}\n" for row in group), encoding="utf-8")
        results = detector.predict(str(manifest), stream=True, imgsz=settings["image_size"], batch=settings["batch_size"],
                                   conf=settings["conf_threshold"], max_det=settings["max_detections"],
                                   device=device, verbose=False, save=False)
        for result in results:
            path = Path(result.path).resolve()
            if path not in lookup:
                raise ValueError(f"YOLO가 요청하지 않은 사진을 반환: {path}")
            row = lookup[path]
            if row["name"] in predictions or tuple(result.orig_shape) != (row["height"], row["width"]):
                raise ValueError(f"YOLO 사진 중복 또는 원본 크기 불일치: {row['name']}")
            boxes = result.boxes.cpu()
            items = []
            for cid, score, box in zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist(), strict=True):
                if not float(cid).is_integer() or int(cid) not in model_map:
                    raise ValueError("YOLO 클래스 번호 오류")
                # 기존 팀 predict와 동일한 유효 상자 필터.
                x1, y1, x2, y2 = box
                if 0 < score <= 1 and 0 <= x1 < x2 <= row["width"] and 0 <= y1 < y2 <= row["height"]:
                    items.append(obj(model_map[int(cid)], score, box))
            predictions[row["name"]] = apply_analysis_nms(items, settings.get("post_nms_iou"))
            if len(predictions) % 50 == 0 or len(predictions) == len(rows):
                print(f"  YOLO {len(predictions)}/{len(rows)}", flush=True)
    return predictions


def predict_faster(spec, rows, settings, device):
    import torch
    from PIL import Image
    from torchvision.transforms.functional import to_tensor
    model = load_submission_model(settings, len(spec["mapping"]), spec["weight"]).to(device)
    predictions = {}
    batch = settings["batch_size"]
    with torch.inference_mode():
        for start in range(0, len(rows), batch):
            group = rows[start:start+batch]
            images = []
            for row in group:
                with Image.open(row["path"]) as photo:
                    images.append(to_tensor(photo.convert("RGB")).to(device))
            for row, output in zip(group, model(images), strict=True):
                items = []
                for label, score, box in zip(output["labels"].cpu().tolist(), output["scores"].cpu().tolist(),
                                             output["boxes"].cpu().tolist(), strict=True):
                    # 모델 안의 0은 배경. 알약 클래스는 1부터 시작한다.
                    if label - 1 not in spec["mapping"]:
                        raise ValueError(f"Faster R-CNN 클래스 번호 오류: {label}")
                    items.append(obj(spec["mapping"][label-1], score, box))
                predictions[row["name"]] = items
            if start // 50 != (start+len(group)) // 50 or len(predictions) == len(rows):
                print(f"  Faster R-CNN {len(predictions)}/{len(rows)}", flush=True)
    return predictions


def predict_adapter(spec, rows, device, names):
    """다른 팀 모델을 연결하는 어댑터 계약.

    팀원이 별도 .py에 다음 함수 하나를 구현한다:
      def predict(*, weights, images, device, class_map, config):
          # weights: Path (모델 파일 또는 실행 폴더)
          # images: list[dict], 각 항목 name/path/width/height. 정답은 전달하지 않음.
          # device: str ('cuda:0', 'cpu', 'mps')
          # class_map: dict[int, int], 팀 class_id -> 원본 category_id
          # config: dict, 같은 실행의 저장 설정 (없으면 {})
          # 학습 금지. 해당 모델 구조 복원, 가중치 로드, eval/inference만 수행.
          # 반환: {image_name: [{"category_id": 원본 정수 ID,
          #                      "score": 0~1 float, "xyxy": [x1,y1,x2,y2]}, ...]}
          # 모든 사진 이름이 있어야 하며 탐지 0개이면 []. 원본 픽셀 좌표.
          # config.conf_threshold가 있으면 그 기준 이상의 모든 유효 검출을 반환.
          # 저장된 데이터/분할 ID가 없으면 --allow-unverified 필요.
          return predictions
    """
    # 명시적으로 지정한 신뢰하는 로컬 Python 파일만 실행한다.
    path = spec["adapter"]
    if not path.is_file():
        raise FileNotFoundError(f"어댑터 파일 없음: {path}")
    loader = importlib.util.spec_from_file_location("pill_custom_adapter", path)
    if loader is None or loader.loader is None:
        raise ValueError(f"Python 어댑터를 불러올 수 없음: {path}")
    module = importlib.util.module_from_spec(loader)
    # 사용자 정의 dataclass 등이 모듈을 찾을 수 있도록 등록한다.
    sys.modules[loader.name] = module
    try:
        loader.loader.exec_module(module)
        # 어댑터에는 정답 상자/라벨을 넘기지 않는다. 모델 추론에는 필요 없다.
        images = [{k: r[k] for k in ("name", "path", "width", "height")} for r in rows]
        result = module.predict(weights=spec["weight"], images=images, device=device,
                                class_map={i: int(v) for i, v in names.items()}, config=dict(spec["cfg"]))
        return result
    finally:
        sys.modules.pop(loader.name, None)


def check_predictions(data, rows, names):
    """누락을 미탐지로 오해하지 않도록 모든 사진의 키가 있어야 한다. 빈 리스트는 정상적인 미탐지."""
    if not isinstance(data, dict) or set(data) != {r["name"] for r in rows}:
        raise ValueError("예측 파일명 목록이 검증 이미지 목록과 다릅니다. 미탐지 사진도 빈 리스트로 반환해야 합니다.")
    allowed = {int(v) for v in names.values()}
    checked = {}
    for row in rows:
        values = data[row["name"]]
        if not isinstance(values, list):
            raise ValueError(f"예측은 객체 목록(list)이어야 합니다: {row['name']}")
        items = []
        for entry in values:
            category, score, box = entry["category_id"], entry["score"], entry["xyxy"]
            if (type(category) is not int or category not in allowed or type(score) not in (float, int)
                    or not math.isfinite(score) or not 0 <= score <= 1 or len(box) != 4
                    or any(type(x) not in (float, int) or not math.isfinite(x) for x in box)):
                raise ValueError(f"잘못된 클래스/점수/좌표: {row['name']} / {entry}")
            x1, y1, x2, y2 = box
            if not (0 <= x1 < x2 <= row["width"] and 0 <= y1 < y2 <= row["height"]):
                raise ValueError(f"원본 이미지 범위를 벗어난 XYXY: {row['name']} / {box}")
            items.append(obj(category, score, box))
        checked[row["name"]] = sorted(items, key=lambda x: -x["score"])
    return checked


def get_predictions(spec, rows, names, audit, args, device, out):
    family = spec["family"]
    settings = {}
    if family == "predictions":
        if spec.get("cache_sha256") and digest_file(spec["weight"]) != spec["cache_sha256"]:
            raise ValueError("선택 후 저장 예측 파일이 변경되었습니다.")
        doc = read_json(spec["weight"])
        if not isinstance(doc, dict) or doc.get("schema_version") != SCHEMA:
            raise ValueError("지원하지 않는 predictions.json schema_version")
        spec["verified"] = validate_provenance([doc], audit, args.allow_unverified) and doc.get("training_provenance_verified") is True
        if not spec["verified"] and not args.allow_unverified:
            raise ValueError("이 예측 파일은 학습 분할의 출처가 확인되지 않았습니다. 확인 후 --allow-unverified 사용.")
        if doc.get("split", "val") != "val":
            raise ValueError("검증 분석에는 val 예측만 사용할 수 있습니다.")
        if getattr(args, "post_nms_iou", None) is not None or getattr(args, "use_saved_post_nms", False) or getattr(args, "no_post_nms", False):
            raise ValueError("저장 예측에는 추가 NMS 옵션을 변경할 수 없습니다. 가중치로 재추론하세요.")
        data = doc["predictions"]
        floor = doc.get("raw_conf_threshold")
        settings = doc.get("inference_settings") or {"post_nms_policy":"unknown_cached"}
        spec["recorded_best_weights_path"] = doc.get("best_weights_path")
        spec["source_weight"] = spec.get("source_weight") or doc.get("best_weights_path")
        spec["source_weight_sha256"] = doc.get("best_weights_sha256") or spec.get("source_weight_sha256")
        if not isinstance(settings, dict):
            raise ValueError("저장 예측의 inference_settings는 JSON 객체여야 합니다.")
    elif family == "adapter":
        data = predict_adapter(spec, rows, device, names)
        floor = spec["cfg"].get("conf_threshold")
    else:
        settings = inference_settings(spec, args, rows)
        floor = settings["conf_threshold"]
        print(f"  imgsz={settings['image_size']} / 모드 {settings['image_size_mode']} / batch={settings['batch_size']} / 추론 conf={floor}", flush=True)
        if family == "yolo":
            data = predict_yolo(spec, rows, settings, device, out)
        else:
            data = predict_faster(spec, rows, settings, device)
    if floor is not None and (type(floor) not in (int, float) or not 0 <= floor < 1 or args.conf < floor):
        raise ValueError(f"{spec['name']}: 분석 신뢰도 기준이 원본 예측의 최저 신뢰도보다 낮거나 기록이 잘못되었습니다.")
    checked = check_predictions(data, rows, names)
    output = dict(schema_version=SCHEMA, model=spec["name"], dataset_id=audit["dataset_id"], split_id=audit["split_id"],
                  training_provenance_verified=bool(spec["verified"]), raw_conf_threshold=floor, split="val",
                  inference_settings=settings, predictions=checked)
    if family == "predictions":
        output.update(best_weights_path=spec.get("source_weight"), best_weights_sha256=spec.get("source_weight_sha256"))
    elif family in {"yolo", "faster_rcnn"} and spec["weight"].is_file():
        output.update(best_weights_path=str(spec["weight"]), best_weights_sha256=spec.get("sha256") or digest_file(spec["weight"]))
    save_json(out / "predictions.json", output)
    spec["settings"] = settings
    spec["floor"] = floor
    return checked


def release_device(device):
    gc.collect()
    if device.startswith("cuda"):
        import torch
        torch.cuda.empty_cache()
    elif device == "mps":
        import torch
        torch.mps.empty_cache()


# ── 객체별 오류 판정 ────────────────────────────────────────────────
def iou(a, b):
    """원본 픽셀 XYXY 상자 2개의 교집합/합집합 면적 비율."""
    overlap = max(0.0, min(a[2], b[2])-max(a[0], b[0])) * max(0.0, min(a[3], b[3])-max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - overlap
    return overlap / union if union > 0 else 0.0


def diagnose(truth, predictions, match_iou, correct_iou):
    """정답 하나 ↔ 예측 하나. 분류가 맞는 충분히 겹친 상자를 먼저 대응한다.
    단계 1: 같은 클래스/엄격 IoU, 단계 2: 같은 클래스/기본 IoU,
    단계 3: 다른 클래스/기본 IoU. 각 단계는 점수 높은 예측부터 최대 IoU 정답을 선택.
    COCO 공식 AP 매칭과는 별도인 원인 분석 규칙이다.
    """
    statuses = [dict(status="missed", pred=None, iou=None) for _ in truth]
    leftover_gt, leftover_pred = set(range(len(truth))), set(range(len(predictions)))
    overlaps = [[iou(p["xyxy"], g["xyxy"]) for g in truth] for p in predictions]
    for same, threshold, stage in ((True, correct_iou, "correct"), (True, match_iou, "localization"),
                                   (False, match_iou, "classification")):
        for pi in sorted(leftover_pred, key=lambda k: (-predictions[k]["score"], k)):
            p = predictions[pi]
            eligible = [gi for gi in leftover_gt if (p["category_id"] == truth[gi]["category_id"]) == same
                        and overlaps[pi][gi] >= threshold]
            if not eligible:
                continue
            gi = max(eligible, key=lambda k: (overlaps[pi][k], -k))
            value = overlaps[pi][gi]
            status = stage if stage != "classification" or value >= correct_iou else "classification+localization"
            statuses[gi] = dict(status=status, pred=pi, iou=value)
            leftover_pred.remove(pi)
            leftover_gt.remove(gi)
    extras = []
    for pi in sorted(leftover_pred):
        closest = max(range(len(truth)), key=lambda g: (overlaps[pi][g], -g), default=None)
        best = overlaps[pi][closest] if closest is not None else 0.0
        if closest is not None and best >= match_iou:
            kind = "duplicate" if predictions[pi]["category_id"] == truth[closest]["category_id"] else "extra_wrong_class"
        else:
            kind = "unmatched"
        extras.append(dict(pred=pi, status=kind, nearest_gt=closest, iou=best))
    return dict(gt=statuses, extras=extras)


def error_tags(status):
    return set() if status == "correct" else set(status.split("+"))


def common_extras(model_data, threshold):
    """다른 모델의 남은 예측을 겹치는 영역별로 묶는다. 같은 모델은 한 그룹에 한 개만,
    모든 그룹 구성원과 IoU 기준을 만족해야 한다(연쇄 겹침으로 다른 객체가 합쳐지는 것을 방지).
    """
    entries = [(name, x, d["predictions"][x["pred"]]) for name, d in model_data.items() for x in d["diagnosis"]["extras"]]
    entries.sort(key=lambda v: (-v[2]["score"], v[0], v[1]["pred"]))
    groups = []
    for name, extra, pred in entries:
        choices = []
        for index, group in enumerate(groups):
            if any(member[0] == name for member in group):
                continue
            minimum = min(iou(pred["xyxy"], member[2]["xyxy"]) for member in group)
            if minimum >= threshold:
                choices.append((minimum, -index, index))
        if choices:
            groups[max(choices)[2]].append((name, extra, pred))
        else:
            groups.append([(name, extra, pred)])
    return [[dict(model=name, pred=extra["pred"], status=extra["status"], category_id=p["category_id"])
             for name, extra, p in group] for group in groups]


def analyze_image(row, truth, model_data, args):
    names = list(model_data)
    common = []
    per_gt = []
    for gi, g in enumerate(truth):
        errors = {name: model_data[name]["diagnosis"]["gt"][gi] for name in names
                  if model_data[name]["diagnosis"]["gt"][gi]["status"] != "correct"}
        tags = Counter(tag for d in errors.values() for tag in error_tags(d["status"]))
        wrong_classes = Counter(model_data[name]["predictions"][d["pred"]]["category_id"] for name, d in errors.items()
                                if "classification" in d["status"])
        record = dict(gt_index=gi, category_id=g["category_id"], error_models=list(errors),
                      shared_types={k: v for k, v in tags.items() if v >= 2},
                      same_wrong_categories={k: v for k, v in wrong_classes.items() if v >= 2},
                      all_models_wrong=len(names) >= 2 and len(errors) == len(names))
        per_gt.append(record)
        if len(errors) >= 2:
            common.append(record)
    groups = common_extras(model_data, args.match_iou)
    common_fp = [g for g in groups if len(g) >= 2]
    bad = [name for name, d in model_data.items() if d["diagnosis"]["extras"] or any(v["status"] != "correct" for v in d["diagnosis"]["gt"])]
    if common or common_fp:
        kind = "common"
    elif len(bad) >= 2:
        kind = "different_objects"
    elif bad:
        kind = "single_model"
    else:
        kind = "clean"
    return dict(name=row["name"], truth=truth, models=model_data, per_gt=per_gt,
                common_gt=common, extra_groups=groups, common_fp=common_fp, error_models=bad, kind=kind)


def team_map(rows, truth_by_name, predictions, category_ids):
    """원래 팀 COCO bbox mAP 계약 유지. 세 지표만 반환한다."""
    maps, _ = coco_evaluation(rows, truth_by_name, predictions, detailed=False)
    return maps


# ── 정밀 위치 분석: 기존 오류 판정과 별도로 원본 픽셀에서 측정 ──────────
# COCO 점수와 개별 GT 진단은 다르다. 아래 AP 표는 실제 COCOeval 결과이며,
# 픽셀 오차 표는 IoU .50에서 대응된 같은 클래스 예측 하나를 고정해 계산한다.
PRECISION_IOUS = tuple(range(50, 100, 5))
EDGE_NAMES = ('x1', 'y1', 'x2', 'y2')
GEOMETRY_KEYS = tuple(f'{k}_error_px' for k in EDGE_NAMES) + (
    'center_x_error_px', 'center_y_error_px', 'width_error_px', 'height_error_px')
PIXEL_BUCKETS = ('<=1', '(1,2]', '(2,3]', '(3,5]', '(5,10]', '>10')
SIZE_BUCKETS = ('<64', '[64,128)', '[128,256)', '>=256')
PRECISION_FIELDS = ('model', 'image', 'gt_number', 'category_id', 'gt_xyxy', 'gt_width_px', 'gt_height_px',
                    'gt_area_px2', 'size_bin', 'diagnostic_status', 'match_source', 'pred_number',
                    'pred_xyxy', 'confidence', 'below_diagnostic_conf', 'iou', 'best_candidate_iou',
                    'best_candidate_conf', 'best_candidate_pred_number', 'candidate_count_iou50',
                    *GEOMETRY_KEYS, 'mean_abs_edge_px', 'max_abs_edge_px', 'relative_max_edge_error',
                    'pixel_bucket', 'within_pixel_tolerance', 'geometry_pattern',
                    'fixed_box_pass95', 'coco_match95', 'coco_pred95_number',
                    'coco_pred95_conf', 'coco_pred95_iou', 'ap95_miss_reason',
                    *(f'coco_match{i}' for i in PRECISION_IOUS if i != 95))


def coco_evaluation(rows, truth_by_name, predictions, *, detailed=False):
    """원래 team_map의 COCO bbox 채점. 상세 모드는 같은 평가 객체의 매칭/precision을 사용한다."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    ids = {name: i for i, name in enumerate(sorted(truth_by_name), 1)}
    anns, detected = [], []
    gt_lookup, dt_lookup = {}, {}
    present = sorted({g['category_id'] for values in truth_by_name.values() for g in values})
    def xywh(box):
        return [box[0], box[1], box[2]-box[0], box[3]-box[1]]
    for row in rows:
        name = row['name']
        for gi, g in enumerate(truth_by_name[name]):
            box = xywh(g['xyxy'])
            aid = len(anns)+1
            gt_lookup[aid] = (name, gi)
            anns.append(dict(id=aid, image_id=ids[name], category_id=g['category_id'], bbox=box,
                             area=box[2]*box[3], iscrowd=0))
        for pi, p in enumerate(predictions[name]):
            dt_lookup[len(detected)+1] = (name, pi)
            detected.append(dict(image_id=ids[name], category_id=p['category_id'], bbox=xywh(p['xyxy']), score=p['score']))
    if not anns:
        raise ValueError('검증 정답 객체가 없습니다.')
    if not detected and not detailed:
        return dict(map50=0., map50_95=0., map75_95=0.), None
    with redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = dict(info={}, images=[dict(id=v) for v in ids.values()],
                          categories=[dict(id=i, name=str(i)) for i in present], annotations=anns)
        gt.createIndex()
        if detected:
            dt = gt.loadRes(detected)
            # COCO.loadRes는 입력 순서대로 1부터 id를 부여한다. 다른 구현이면 조용히 잘못 대응하지 않는다.
            if detailed and any(a.get('id') != i for i,a in enumerate(dt.dataset['annotations'], 1)):
                raise RuntimeError('COCO 예측 ID 부여 방식이 예상과 다릅니다.')
        else:
            # loadRes([])를 지원하지 않는 pycocotools 버전도 있다.
            dt = COCO()
            dt.dataset = dict(info={}, images=gt.dataset['images'], categories=gt.dataset['categories'], annotations=[])
            dt.createIndex()
        scorer = COCOeval(gt, dt, 'bbox')
        scorer.evaluate()
        scorer.accumulate()
    p = scorer.eval['precision'][:, :, :, 0, -1]
    def avg(a):
        valid = a[a >= 0]
        return float(valid.mean()) if valid.size else None
    maps = dict(map50=avg(p[0]), map50_95=avg(p), map75_95=avg(p[5:]))
    if not detailed:
        return maps, None
    params = scorer.params
    if ([round(float(x)*100) for x in params.iouThrs] != list(PRECISION_IOUS)
            or params.areaRngLbl[0] != 'all' or params.maxDets[-1] != 100 or not params.useCats):
        raise RuntimeError('팀 COCO 평가의 IoU/area/maxDet 설정과 다릅니다.')
    matches = {key: [None]*len(PRECISION_IOUS) for key in gt_lookup.values()}
    totals = [Counter() for _ in PRECISION_IOUS]
    per_class_counts = {int(c): [Counter() for _ in PRECISION_IOUS] for c in params.catIds}
    ranked_detections = defaultdict(list)  # IoU50/95만 객체별 FP 순위 기록
    # 공식 evalImgs: 이미지·클래스·면적별, maxDet=100의 일대일 매칭.
    for entry in scorer.evalImgs:
        if entry is None or list(entry['aRng']) != list(params.areaRng[0]) or entry['maxDet'] != 100:
            continue
        category = int(entry['category_id'])
        for ti in range(len(PRECISION_IOUS)):
            counts = Counter()
            for gi, gid in enumerate(entry['gtIds']):
                if entry['gtIgnore'][gi]:
                    continue
                did = int(entry['gtMatches'][ti,gi])
                counts['gt'] += 1
                counts['fn' if not did else 'tp'] += 1
                if did:
                    gkey, dkey = gt_lookup[int(gid)], dt_lookup[did]
                    if gkey[0] != dkey[0]:
                        raise RuntimeError('COCO 매칭의 이미지 연결이 일치하지 않습니다.')
                    matches[gkey][ti] = dkey[1]
            for di, did in enumerate(entry['dtIds']):
                if entry['dtIgnore'][ti,di]:
                    counts['ignored_predictions'] += 1
                    continue
                matched = bool(entry['dtMatches'][ti,di])
                if not matched:
                    counts['fp'] += 1
                if ti in (0,len(PRECISION_IOUS)-1):
                    name, pi = dt_lookup[int(did)]
                    ranked_detections[(PRECISION_IOUS[ti],category)].append((name,pi,matched))
            totals[ti].update(counts)
            per_class_counts[category][ti].update(counts)
    count_keys = ('gt','tp','fp','fn','ignored_predictions')
    threshold_rows = []
    for ti, threshold in enumerate(PRECISION_IOUS):
        c = totals[ti]
        threshold_rows.append(dict(iou=threshold/100, ap=avg(p[ti]), **{k:c[k] for k in count_keys},
                                   recall_all_scores=c['tp']/c['gt'] if c['gt'] else None,
                                   precision_all_scores=c['tp']/(c['tp']+c['fp']) if c['tp']+c['fp'] else None))
    class_rows = []
    for ci, cat in enumerate(params.catIds):
        cat = int(cat)
        ap50_95 = avg(p[:,:,ci])
        ap75_95 = avg(p[5:,:,ci])
        n = len(params.catIds)

        class_rows.append(dict(
            category_id=cat,
            gt_count=per_class_counts[cat][0]['gt'],
            map50_95=ap50_95,
            map75_95=ap75_95,
            map50_95_loss_contribution=(1-ap50_95)/n if ap50_95 is not None else None,
            map75_95_loss_contribution=(1-ap75_95)/n if ap75_95 is not None else None,
            **{f'ap{i}':avg(p[ti,:,ci]) for ti,i in enumerate(PRECISION_IOUS)},
            **{f'fn{i}':per_class_counts[cat][ti]['fn'] for ti,i in enumerate(PRECISION_IOUS)}
        ))
    if any(c['gt'] != len(gt_lookup) or c['tp']+c['fn'] != c['gt'] for c in totals):
        raise RuntimeError('COCO GT 매칭 집계가 전체 정답과 일치하지 않습니다.')
    false_positives = []
    for (threshold,cat), entries in sorted(ranked_detections.items()):
        # 동일 클래스에서 실제 COCO accumulate와 같은 이미지 ID/안정 정렬 tie-break.
        ranked = sorted(entries,key=lambda item:(-predictions[item[0]][item[1]]['score'],ids[item[0]],item[1]))
        last_tp = max((rank for rank,item in enumerate(ranked,1) if item[2]),default=None)
        for rank,(name,pi,matched) in enumerate(ranked,1):
            if matched:
                continue
            pred=predictions[name][pi]
            gts=truth_by_name[name]
            best_same=max(((iou(g['xyxy'],pred['xyxy']),gi) for gi,g in enumerate(gts) if g['category_id']==cat),default=None,key=lambda z:(z[0],-z[1]))
            best_any=max(((iou(g['xyxy'],pred['xyxy']),gi) for gi,g in enumerate(gts)),default=None,key=lambda z:(z[0],-z[1]))
            false_positives.append(dict(iou_threshold=threshold/100,category_id=cat,image=name,pred_number=pi+1,
                                        score=pred['score'],pred_xyxy=pred['xyxy'],class_rank=rank,last_tp_rank=last_tp,
                                        before_last_tp=rank<last_tp if last_tp is not None else None,
                                        nearest_same_gt_number=best_same[1]+1 if best_same else None,
                                        nearest_same_iou=best_same[0] if best_same else None,
                                        nearest_gt_number=best_any[1]+1 if best_any else None,
                                        nearest_gt_category_id=gts[best_any[1]]['category_id'] if best_any else None,
                                        nearest_gt_iou=best_any[0] if best_any else None))
    for threshold in (50,95):
        if sum(r['iou_threshold']==threshold/100 for r in false_positives)!=totals[PRECISION_IOUS.index(threshold)]['fp']:
            raise RuntimeError('COCO FP 세부 기록과 전체 집계 불일치')
    return maps, dict(matches=matches, thresholds=threshold_rows, classes=class_rows, false_positives=false_positives,
                      evaluated_categories=len(present), absent_category_predictions=sum(
                          p['category_id'] not in present for values in predictions.values() for p in values))


def pixel_bucket(value):
    return next((label for edge,label in zip((1,2,3,5,10), PIXEL_BUCKETS) if value <= edge+1e-9), '>10')


def size_bucket(w, h):
    return next((label for edge,label in zip((64,128,256), SIZE_BUCKETS) if min(w,h) < edge), '>=256')


def measure_geometry(gt, pred):
    """연속 좌표 그대로 계산. signed=예측−GT. 양수 x는 오른쪽, 양수 y는 아래쪽."""
    gx1,gy1,gx2,gy2 = gt
    dx1,dy1,dx2,dy2 = (p-g for p,g in zip(pred,gt,strict=True))
    cx,cy = (dx1+dx2)/2,(dy1+dy2)/2
    dw,dh = dx2-dx1,dy2-dy1
    errors = [dx1,dy1,dx2,dy2]
    maximum = max(map(abs,errors))
    # 중심 이동 vs 폭/높이 변화로 인한 경계 이동의 크기. 분류는 진단용 휴리스틱.
    shift, resize = max(abs(cx),abs(cy)), max(abs(dw),abs(dh))/2
    if maximum <= 1e-9:
        pattern = 'exact'
    elif shift > 2*resize:
        pattern = 'translation_dominant'
    elif resize > 2*shift:
        pattern = 'size_dominant'
    else:
        pattern = 'mixed'
    return dict(zip(GEOMETRY_KEYS, (*errors,cx,cy,dw,dh)),
                mean_abs_edge_px=sum(map(abs,errors))/4,max_abs_edge_px=maximum,
                relative_max_edge_error=max(abs(dx1)/(gx2-gx1),abs(dx2)/(gx2-gx1),
                                            abs(dy1)/(gy2-gy1),abs(dy2)/(gy2-gy1)),
                pixel_bucket=pixel_bucket(maximum),geometry_pattern=pattern)


def precision_objects(model, rows, truth, raw, diagnoses, details, args):
    """모든 GT 1행씩. COCO .50 매칭을 고정해 정밀도 비교. --no-map일 때 별도 진단 대응 사용."""
    records = []
    for row in rows:
        name = row['name']; predictions = raw[name]; ground = truth[name]
        fallback = diagnose(ground, predictions, .5, .5)['gt'] if details is None else None
        for gi,g in enumerate(ground):
            w,h = g['xyxy'][2]-g['xyxy'][0],g['xyxy'][3]-g['xyxy'][1]
            candidates = [(iou(g['xyxy'],p['xyxy']), p['score'], pi) for pi,p in enumerate(predictions)
                          if p['category_id'] == g['category_id']]
            best = max(candidates, key=lambda c:(c[0],c[1],-c[2]), default=None)
            matched = details['matches'][(name,gi)] if details is not None else None
            pi = matched[0] if matched is not None else fallback[gi]['pred'] if fallback[gi]['status']=='correct' else None
            p = predictions[pi] if pi is not None else None
            r = dict.fromkeys(PRECISION_FIELDS)
            r.update(model=model,image=name,gt_number=gi+1,category_id=g['category_id'],gt_xyxy=g['xyxy'],
                     gt_width_px=w,gt_height_px=h,gt_area_px2=w*h,size_bin=size_bucket(w,h),
                     diagnostic_status=diagnoses[name]['gt'][gi]['status'],
                     match_source='coco_iou50' if details is not None else 'diagnostic_iou50_no_coco',
                     best_candidate_iou=best[0] if best else None,best_candidate_conf=best[1] if best else None,
                     best_candidate_pred_number=best[2]+1 if best else None,
                     candidate_count_iou50=sum(c[0]>=.5 for c in candidates))
            if p is not None:
                r.update(pred_number=pi+1,pred_xyxy=p['xyxy'],confidence=p['score'],
                         below_diagnostic_conf=p['score']<args.conf,iou=iou(g['xyxy'],p['xyxy']))
                r.update(measure_geometry(g['xyxy'],p['xyxy']))
                r['within_pixel_tolerance'] = r['max_abs_edge_px'] <= args.pixel_tolerance+1e-9
                r['fixed_box_pass95'] = r['iou'] >= .95
            if matched is not None:
                for ti,threshold in enumerate(PRECISION_IOUS):
                    r[f'coco_match{threshold}'] = matched[ti] is not None
                if matched[-1] is not None:
                    p95 = predictions[matched[-1]]
                    r.update(coco_pred95_number=matched[-1]+1,coco_pred95_conf=p95['score'],
                             coco_pred95_iou=iou(g['xyxy'],p95['xyxy']))
                    r['ap95_miss_reason'] = 'matched'
                elif best is not None and best[0] >= .95:
                    r['ap95_miss_reason'] = 'candidate_ge95_but_unmatched'
                elif p is not None:
                    r['ap95_miss_reason'] = 'same_class_iou50_but_no_ge95_candidate'
                elif best is None:
                    r['ap95_miss_reason'] = 'no_same_class_candidate'
                elif best[0] < .5:
                    r['ap95_miss_reason'] = 'same_class_candidate_below50'
                else:
                    r['ap95_miss_reason'] = 'candidate_ge50_but_unmatched'
            records.append(r)
    return records


def distribution(values):
    from statistics import mean, median
    xs = sorted(values)
    if not xs:
        return dict(n=0,mean=None,median=None,p95=None,max=None)
    index = .95*(len(xs)-1); low = int(index); high = min(low+1,len(xs)-1)
    return dict(n=len(xs),mean=mean(xs),median=median(xs),p95=xs[low]+(xs[high]-xs[low])*(index-low),max=xs[-1])


def geometry_summary(records):
    paired = [r for r in records if r['pred_number'] is not None]
    valid_coco = [r for r in records if r['coco_match95'] is not None]
    return dict(gt_count=len(records),matched_count=len(paired),unmatched_count=len(records)-len(paired),
                below_conf=sum(r['below_diagnostic_conf'] is True for r in paired),
                iou=distribution([r['iou'] for r in paired]),
                max_abs_edge=distribution([r['max_abs_edge_px'] for r in paired]),
                mean_abs_edge=distribution([r['mean_abs_edge_px'] for r in paired]),
                within_tolerance=sum(r['within_pixel_tolerance'] is True for r in paired),
                fixed_box_below95=sum(r['fixed_box_pass95'] is False for r in paired),
                coco95_missed=sum(r['coco_match95'] is False for r in valid_coco) if valid_coco else None,
                pixel_buckets={k:sum(r['pixel_bucket']==k for r in paired) for k in PIXEL_BUCKETS},
                fixed_iou95_failure_pixel_buckets={k:sum(r['pixel_bucket']==k and r['fixed_box_pass95'] is False for r in paired) for k in PIXEL_BUCKETS},
                coco95_missed_within_tolerance=sum(r['coco_match95'] is False and r['within_pixel_tolerance'] is True for r in valid_coco) if valid_coco else None,
                coco95_missed_without_iou50_match=sum(r['coco_match95'] is False and r['pred_number'] is None for r in valid_coco) if valid_coco else None,
                patterns=dict(Counter(r['geometry_pattern'] for r in paired)),
                miss_reasons=dict(Counter(r['ap95_miss_reason'] for r in valid_coco if r['coco_match95'] is False)),
                edges={key:dict(signed=distribution([r[key] for r in paired]),
                                absolute=distribution([abs(r[key]) for r in paired]),
                                positive=sum(r[key]>1e-9 for r in paired),negative=sum(r[key]<-1e-9 for r in paired),
                                zero=sum(abs(r[key])<=1e-9 for r in paired)) for key in GEOMETRY_KEYS})


def localization_counterfactual(rows, truth, raw, objects, category_ids):
    """GT를 이용한 진단 전용 가상 채점. 실제 예측/가중치/제출 파일은 절대로 바꾸지 않는다.
    IoU50 COCO 매칭 예측의 좌표만 정답 좌표로 바꾸고 점수·클래스·개수·순서를 유지.
    AP 차이는 이 개입의 효과이며 독립적인 오류 원인 분해나 달성 가능한 실제 점수가 아니다.
    """
    corrected = {name:[dict(p) for p in values] for name,values in raw.items()}
    changed = 0
    used = set()
    for r in objects:
        if r['match_source'] != 'coco_iou50' or r['pred_number'] is None:
            continue
        key = (r['image'],r['pred_number']-1)
        if key in used:
            raise RuntimeError('가상 분석에서 같은 예측을 두 번 수정하려고 합니다.')
        used.add(key)
        p = corrected[key[0]][key[1]]
        g = truth[key[0]][r['gt_number']-1]
        if p['category_id'] != g['category_id']:
            raise RuntimeError('가상 분석의 클래스 대응 불일치')
        changed += p['xyxy'] != g['xyxy']
        p['xyxy'] = list(g['xyxy'])
    return dict(changed_boxes=changed,matched_boxes=len(used),maps=team_map(rows,truth,corrected,category_ids))


def flatten_geometry(group, summary):
    return {**group, **{k:summary[k] for k in ('gt_count','matched_count','unmatched_count','below_conf','within_tolerance','fixed_box_below95','coco95_missed','coco95_missed_within_tolerance','coco95_missed_without_iou50_match')},
            'mean_iou':summary['iou']['mean'],'p95_max_abs_edge_px':summary['max_abs_edge']['p95'],
            'median_max_abs_edge_px':summary['max_abs_edge']['median'],'mean_max_abs_edge_px':summary['max_abs_edge']['mean'],
            'mean_abs_edge_px':summary['mean_abs_edge']['mean']}


def precision_pairwise(by_model):
    from itertools import combinations
    paired, summaries = [], []
    for a,b in combinations(by_model,2):
        left = {(r['image'],r['gt_number']):r for r in by_model[a]}
        right = {(r['image'],r['gt_number']):r for r in by_model[b]}
        if left.keys()!=right.keys():
            raise ValueError('정밀 분석 모델별 정답 목록 불일치')
        local = []
        for key,x in left.items():
            y = right[key]
            both = x['iou'] is not None and y['iou'] is not None
            z = dict(first=a,second=b,image=key[0],gt_number=key[1],category_id=x['category_id'],
                     first_iou=x['iou'],second_iou=y['iou'],iou_delta_second_minus_first=y['iou']-x['iou'] if both else None,
                     first_max_edge_px=x['max_abs_edge_px'],second_max_edge_px=y['max_abs_edge_px'],
                     edge_delta_second_minus_first=y['max_abs_edge_px']-x['max_abs_edge_px'] if both else None,
                     first_coco95=x['coco_match95'],second_coco95=y['coco_match95'])
            local.append(z)
        both = [r for r in local if r['iou_delta_second_minus_first'] is not None]
        comparable = [r for r in local if r['first_coco95'] is not None and r['second_coco95'] is not None]
        summaries.append(dict(first=a,second=b,gt_count=len(local),both_matched=len(both),
                              mean_iou_delta=distribution([r['iou_delta_second_minus_first'] for r in both])['mean'],
                              mean_max_edge_delta_px=distribution([r['edge_delta_second_minus_first'] for r in both])['mean'],
                              second_only_coco95=sum(not r['first_coco95'] and r['second_coco95'] for r in comparable) if comparable else None,
                              first_only_coco95=sum(r['first_coco95'] and not r['second_coco95'] for r in comparable) if comparable else None,
                              both_miss_coco95=sum(not r['first_coco95'] and not r['second_coco95'] for r in comparable) if comparable else None))
        paired.extend(local)
    return summaries,paired


def precision_charts(out, by_model, details_by_model):
    """matplotlib은 기존 학습 보고서에서도 사용하는 선택적 라이브러리. 미설치 시 CSV/표/PNG 확대는 유지."""
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError as error:
        return [],str(error)
    chart_dir = out/'precision_charts'; chart_dir.mkdir()
    files = []
    def save(fig, name, caption):
        path=chart_dir/name
        try:
            fig.tight_layout(); fig.savefig(path,dpi=140,facecolor='white')
        finally:
            plt.close(fig)
        files.append((path.relative_to(out).as_posix(),caption))
    if any(d is not None for d in details_by_model.values()):
        fig,ax=plt.subplots(figsize=(10,4.2))
        for name,d in details_by_model.items():
            if d is not None:
                ax.plot([r['iou'] for r in d['thresholds']],[r['ap'] for r in d['thresholds']],marker='o',label=name)
        ax.set(xlabel='IoU threshold',ylabel='COCO AP',title='AP by IoU threshold',xticks=[i/100 for i in PRECISION_IOUS]); ax.grid(alpha=.25); ax.legend(fontsize=8)
        save(fig,'ap_by_iou.png','IoU 기준별 실제 COCO AP (y축 자동 확대)')
    for index,(name,objects) in enumerate(by_model.items(),1):
        matched=[r for r in objects if r['iou'] is not None]
        if matched:
            fig,axes=plt.subplots(2,2,figsize=(11,7.8)); a,b,c,d=axes.flat
            summary=geometry_summary(objects)
            a.bar(PIXEL_BUCKETS,[summary['pixel_buckets'][k] for k in PIXEL_BUCKETS]); a.set(title='Max absolute edge error',xlabel='Original pixel error bin',ylabel='Matched GT count')
            # ECDF는 극단치를 버리지 않고 전체 오차를 표시한다.
            values=sorted(r['max_abs_edge_px'] for r in matched)
            a2=b; a2.step([0]+values,[0]+[(i+1)/len(values) for i in range(len(values))],where='post'); a2.axvline(2,ls='--',color='gray'); a2.set(title='Cumulative edge error',xlabel='Max absolute edge error (px)',ylabel='Fraction of matched GT',ylim=(0,1.02))
            c.boxplot([[r[k] for r in matched] for k in GEOMETRY_KEYS[:4]],showfliers=True)
            c.set_xticks([1,2,3,4],['Left x1','Top y1','Right x2','Bottom y2']); c.axhline(0,color='gray',lw=1); c.set(title='Signed edge error (pred - GT)',ylabel='Pixels')
            d.scatter([min(r['gt_width_px'],r['gt_height_px']) for r in matched],[r['iou'] for r in matched],s=8,alpha=.4); d.axhline(.95,ls='--',color='gray'); d.set(title='Object size vs fixed-match IoU',xlabel='GT shorter side (px)',ylabel='IoU')
            for ax in axes.flat: ax.grid(alpha=.2)
            save(fig,f'model_{index:02d}_geometry.png',f'{name}: 픽셀 오차 분포·누적 비율·방향·객체 크기')
        details=details_by_model[name]
        if details is not None and details['classes']:
            worst=sorted(details['classes'],key=lambda r:(r['map75_95'] if r['map75_95'] is not None else 2,r['category_id']))[:15][::-1]
            fig,ax=plt.subplots(figsize=(9,5)); labels=[f"K-{r['category_id']:06d} (n={r['gt_count']})" for r in worst]
            ax.barh(labels,[r['map75_95'] for r in worst],label='mAP75-95'); ax.scatter([r['ap95'] for r in worst],range(len(worst)),marker='D',s=22,label='AP95'); ax.set(xlim=(0,1.01),xlabel='AP',title='Lowest class mAP75-95 (with AP95)'); ax.legend(); ax.grid(axis='x',alpha=.25)
            save(fig,f'model_{index:02d}_classes.png',f'{name}: mAP75-95가 낮은 클래스 15종과 AP95')
    return files,None


def zoom_geometry_panel(image, gt, pred, destination, zoom):
    """손실 없는 PNG. 전체 객체 + 네 경계 중앙 확대. 좌표 계산은 렌더링 반올림과 독립."""
    from PIL import Image,ImageDraw,ImageFont
    font=ImageFont.load_default()
    # 객체 전체의 범위를 포함하되 지나치게 큰 출력은 제한. 확대는 최근접 픽셀 복제.
    union=[min(gt[0],pred[0]) if pred else gt[0],min(gt[1],pred[1]) if pred else gt[1],
           max(gt[2],pred[2]) if pred else gt[2],max(gt[3],pred[3]) if pred else gt[3]]
    def crop_panel(bounds, scale, overlay=True):
        x1,y1,x2,y2=bounds
        crop=image.crop(bounds).resize(((x2-x1)*scale,(y2-y1)*scale),Image.Resampling.NEAREST)
        if overlay:
            draw=ImageDraw.Draw(crop)
            def transform(box): return [(box[0]-x1)*scale,(box[1]-y1)*scale,(box[2]-x1)*scale,(box[3]-y1)*scale]
            # 실선 GT/점선 예측: 같은 경계가 겹쳐도 GT가 일부 보인다. 선 폭은 출력 1px.
            draw.rectangle(transform(gt),outline='#00d879',width=1)
            if pred:
                a,b,c,d=transform(pred)
                # 큰 좌표의 반복을 제한하기 위해 실제 확대 그림 범위에서만 점선 그린다.
                for y in (b,d):
                    if 0<=y<crop.height:
                        for x in range(max(0,math.floor(a)),min(crop.width,math.ceil(c)),8):
                            draw.line((x,y,min(x+4,c),y),fill='#ff3158',width=1)
                for x in (a,c):
                    if 0<=x<crop.width:
                        for y in range(max(0,math.floor(b)),min(crop.height,math.ceil(d)),8):
                            draw.line((x,y,x,min(y+4,d)),fill='#ff3158',width=1)
        return crop
    bounds=(max(0,math.floor(union[0])-12),max(0,math.floor(union[1])-12),
            min(image.width,math.ceil(union[2])+12),min(image.height,math.ceil(union[3])+12))
    # 원본 사진 전체가 매우 큰 경우에도 보고서 크기를 제한. 1배보다 작아지지 않는다.
    scale=max(1,min(3,700//max(bounds[2]-bounds[0],bounds[3]-bounds[1])))
    raw=crop_panel(bounds,scale,False); overlay=crop_panel(bounds,scale,True)
    gx1,gy1,gx2,gy2=gt; cx,cy=(gx1+gx2)/2,(gy1+gy2)/2
    patches=[]
    for title,x,y in [('Left x1',gx1,cy),('Top y1',cx,gy1),('Right x2',gx2,cy),('Bottom y2',cx,gy2)]:
        xx,yy=math.floor(x),math.floor(y)
        # 40×40 원본 픽셀 영역, 이미지 밖은 검은색. 모든 패널 동일한 배율.
        patch=crop_panel((xx-20,yy-20,xx+20,yy+20),zoom,True)
        patches.append((title,patch))
    pad=12; patch_width=40*zoom; patch_height=patch_width
    width=max(raw.width*2+pad*3,patch_width*2+pad*3,400)
    height=raw.height+2*(patch_height+30)+100
    canvas=Image.new('RGB',(width,height),'#17212e'); draw=ImageDraw.Draw(canvas)
    draw.text((pad,8),f'Original pixels | GT green / prediction pink dashed | overview {scale}x, edges {zoom}x',font=font,fill='white')
    draw.text((pad,28),'Raw crop',font=font,fill='white'); draw.text((raw.width+2*pad,28),'Overlay',font=font,fill='white')
    canvas.paste(raw,(pad,44)); canvas.paste(overlay,(raw.width+2*pad,44))
    top=raw.height+60
    for i,(title,patch) in enumerate(patches):
        x=pad+(i%2)*(patch_width+pad); y=top+(i//2)*(patch_height+30)
        draw.text((x,y),title,font=font,fill='white'); canvas.paste(patch,(x,y+15))
    canvas.save(destination,format='PNG',compress_level=4)


def build_precision_report(out, rows, by_model, details_by_model, oracle_by_model, specs, args):
    """모든 GT를 CSV에 남기고 확인 우선순위가 높은 객체를 제한 수만큼 PNG로 표시."""
    objects=[r for records in by_model.values() for r in records]
    overall={name:geometry_summary(records) for name,records in by_model.items()}
    threshold_rows=[dict(model=name,**r) for name,d in details_by_model.items() if d is not None for r in d['thresholds']]
    fp_rows=[dict(model=name,**r) for name,d in details_by_model.items() if d is not None for r in d['false_positives']]
    pixel_rows=[dict(model=name,max_edge_bucket=k,matched_count=s['pixel_buckets'][k],fixed_iou95_failure_count=s['fixed_iou95_failure_pixel_buckets'][k]) for name,s in overall.items() for k in PIXEL_BUCKETS]
    class_ap={(name,r['category_id']):r for name,d in details_by_model.items() if d is not None for r in d['classes']}
    classes=[]; sizes=[]; images=[]; edges=[]
    for name,records in by_model.items():
        for key in GEOMETRY_KEYS:
            s=overall[name]['edges'][key]
            edges.append(dict(model=name,coordinate=key,n=s['signed']['n'],mean_signed_px=s['signed']['mean'],median_signed_px=s['signed']['median'],
                              mean_abs_px=s['absolute']['mean'],p95_abs_px=s['absolute']['p95'],positive=s['positive'],negative=s['negative'],zero=s['zero']))
        for field,target in [('category_id',classes),('size_bin',sizes),('image',images)]:
            grouped=defaultdict(list)
            for r in records: grouped[r[field]].append(r)
            for key,group in sorted(grouped.items()):
                z=flatten_geometry(dict(model=name,**{field:key}),geometry_summary(group))
                if field=='category_id':
                    ap=class_ap.get((name,key),{})
                    z.update({k:ap.get(k) for k in ('map50_95','map75_95','map50_95_loss_contribution','map75_95_loss_contribution',*(f'ap{i}' for i in PRECISION_IOUS),*(f'fn{i}' for i in PRECISION_IOUS))})
                target.append(z)
    pairs,paired=precision_pairwise(by_model)
    output=out/'precision'; output.mkdir()
    def table(filename,data,fields):
        write_csv(output/filename,fields,data)
    table('object_geometry.csv',objects,list(PRECISION_FIELDS))
    flat=[flatten_geometry(dict(model=name),s) for name,s in overall.items()]
    table('model_geometry.csv',flat,list(flat[0]))
    for filename,data,fields in [('edge_bias.csv',edges,['model','coordinate','n','mean_signed_px','median_signed_px','mean_abs_px','p95_abs_px','positive','negative','zero']),
        ('ap_by_iou.csv',threshold_rows,['model','iou','ap','gt','tp','fp','fn','ignored_predictions','recall_all_scores','precision_all_scores']),
        ('pixel_error_distribution.csv',pixel_rows,['model','max_edge_bucket','matched_count','fixed_iou95_failure_count']),
        ('coco_fp50_95.csv',fp_rows,['model','iou_threshold','category_id','image','pred_number','score','pred_xyxy','class_rank','last_tp_rank','before_last_tp','nearest_same_gt_number','nearest_same_iou','nearest_gt_number','nearest_gt_category_id','nearest_gt_iou']),
        ('class_geometry_ap.csv',classes,list(classes[0]) if classes else ['model','category_id']),
        ('size_geometry.csv',sizes,list(sizes[0]) if sizes else ['model','size_bin']),
        ('image_geometry.csv',images,list(images[0]) if images else ['model','image']),
        ('pairwise_geometry.csv',pairs,list(pairs[0]) if pairs else ['first','second','gt_count','both_matched','mean_iou_delta','mean_max_edge_delta_px','second_only_coco95','first_only_coco95','both_miss_coco95']),
        ('paired_objects.csv',paired,list(paired[0]) if paired else ['first','second','image','gt_number','category_id','first_iou','second_iou','iou_delta_second_minus_first','first_max_edge_px','second_max_edge_px','edge_delta_second_minus_first','first_coco95','second_coco95'])]:
        table(filename,data,fields)
    by_gt=defaultdict(list)
    for r in objects: by_gt[(r['image'],r['gt_number'])].append(r)
    shared=[]; ranked=[]
    for key,group in by_gt.items():
        failures=sum(r['coco_match95'] is False for r in group)
        bad=[r for r in group if r['fixed_box_pass95'] is False or (r['max_abs_edge_px'] is not None and not r['within_pixel_tolerance'])]
        missing=sum(r['pred_number'] is None for r in group)
        if failures or bad or missing:
            ranked.append((key,group,failures,len(bad),missing))
        if len(bad)>=2:
            # 여러 모델에서 같은 GT의 동일 방향 경계 오차는 검토 후보일 뿐, 정답 오류 증명 아님.
            same_direction=[k for k in GEOMETRY_KEYS[:4] if sum(r[k]>args.pixel_tolerance/2 for r in bad)>=2 or sum(r[k]<-args.pixel_tolerance/2 for r in bad)>=2]
            shared.append(dict(image=key[0],gt_number=key[1],category_id=group[0]['category_id'],models=' | '.join(r['model'] for r in bad),
                               model_count=len(bad),coco95_miss_models=failures,same_direction_edges=' | '.join(same_direction)))
    table('shared_geometry_candidates.csv',shared,['image','gt_number','category_id','models','model_count','coco95_miss_models','same_direction_edges'])
    ranked.sort(key=lambda x:(-x[2],-x[4],-x[3],min((r['iou'] for r in x[1] if r['iou'] is not None),default=0),
                              -max((r['max_abs_edge_px'] or 0 for r in x[1]),default=0),x[0]))
    selected=ranked[:args.precision_top] if args.precision_top else ranked
    cases=[]; lookup={r['name']:r for r in rows}
    from PIL import Image
    zoom_dir=output/'zoom'; zoom_dir.mkdir()
    for i,(key,group,failures,bad,missing) in enumerate(selected,1):
        with Image.open(lookup[key[0]]['path']) as opened: image=opened.convert('RGB')
        panels=[]
        for j,r in enumerate(group,1):
            dest=zoom_dir/f'gt_{i:04d}_model_{j:02d}.png'
            # 원시 IoU50 매칭 상자가 없으면 GT만 표시. 임의로 잘못된 상자 연결 금지.
            zoom_geometry_panel(image,r['gt_xyxy'],r['pred_xyxy'],dest,args.zoom)
            panels.append((r,dest.relative_to(out).as_posix()))
        cases.append(dict(image=key[0],gt_number=key[1],category_id=group[0]['category_id'],panels=panels,
                          coco95_missed=failures,bad_geometry=bad,unmatched=missing))
    try:
        charts,chart_error=precision_charts(out,by_model,details_by_model)
    except (OSError,ValueError,RuntimeError,TypeError,AttributeError) as error:
        charts,chart_error=[],str(error)
        print(f'정밀 차트 생성 실패 (CSV·PNG·표 유지): {error}',file=sys.stderr,flush=True)
    result=dict(schema_version=1,pixel_tolerance=args.pixel_tolerance,zoom=args.zoom,gt_candidates=len(ranked),rendered_candidates=len(cases),
                geometry=overall,ap_available={name:d is not None for name,d in details_by_model.items()},
                ap_metadata={name:{k:d[k] for k in ('evaluated_categories','absent_category_predictions')} if d is not None else None for name,d in details_by_model.items()},
                oracle=oracle_by_model,charts_error=chart_error,pairwise=pairs,shared_candidates=len(shared),
                candidate_policy='COCO95 miss OR fixed matched box IoU<.95 OR max edge error above tolerance OR no same-class IoU50 match. All GT measured; PNG limit only.')
    save_json(output/'precision_summary.json',result)
    return dict(summary=result,flat=flat,thresholds=threshold_rows,classes=classes,sizes=sizes,edges=edges,cases=cases,charts=charts,
                pixels=pixel_rows,false_positives=fp_rows,
                files=sorted(p.relative_to(out).as_posix() for p in output.glob('*') if p.is_file()))


def precision_html(precision, specs):
    """기존 index.html에 통합. 별도 HTML 파일의 하위 링크를 누락하지 않게 한다."""
    s=precision['summary']; parts=['<h2 id="precision-analysis">경계 상자 정밀 분석 · 원본 픽셀</h2><div class="panel">',
        '<p>기존 오류 판정은 설정된 신뢰도/IoU 기준의 진단입니다. 아래 픽셀 측정은 저장된 전체 예측(원래 신뢰도 하한 이후)에서 COCO IoU 0.50에 매칭된 같은 클래스의 예측 상자 하나를 고정합니다. COCO가 미계산된 경우에는 별도의 IoU 0.50 진단 대응을 사용하고 AP/COCO 매칭 정보는 미계산으로 표시합니다.</p>',
        '<p>좌표 오차 = 예측−GT (원본 픽셀, 소수 좌표 유지). x 양수는 오른쪽, y 양수는 아래쪽. 최대 경계 오차는 네 경계 절대 오차 중 최대값. 미매칭 GT에는 오차 0을 대입하지 않습니다. IoU95 매칭은 IoU50에서 선택된 예측과 달라질 수 있습니다.</p>',
        f'<p>픽셀 허용 기준 {s["pixel_tolerance"]:g}px · 확대 후보 {s["gt_candidates"]:,}개 중 {s["rendered_candidates"]:,}개 표시 (CSV는 모든 정답 객체 포함) · 공유 위치 오류 의심 후보 {s["shared_candidates"]:,}개. 사람의 원본 라벨 검토가 필요합니다.</p>']
    def fmt(value):
        if value is None: return '미계산'
        if isinstance(value,bool): return '예' if value else '아니오'
        if isinstance(value,float): return f'{value:.6f}'
        return esc(value)
    def table(title,rows,columns):
        parts.append(f'<h3>{esc(title)}</h3><div class="scroll"><table><thead><tr>'+''.join(f'<th>{esc(label)}</th>' for _,label in columns)+'</tr></thead><tbody>')
        for r in rows:
            parts.append('<tr>'+''.join(f'<td>{fmt(r.get(k))}</td>' for k,_ in columns)+'</tr>')
        if not rows: parts.append(f'<tr><td colspan="{len(columns)}">기록 없음 / 미계산</td></tr>')
        parts.append('</tbody></table></div>')
    table('모델별 전체 GT 정밀도',precision['flat'],[(k,l) for k,l in [('model','모델'),('gt_count','GT'),('matched_count','IoU50 매칭'),('unmatched_count','미매칭'),('below_conf','진단 conf 미만'),('mean_iou','평균 IoU'),('median_max_abs_edge_px','최대 경계오차 중앙값(px)'),('p95_max_abs_edge_px','최대 경계오차 P95(px)'),('within_tolerance','픽셀 허용범위 이내'),('fixed_box_below95','고정 상자 IoU<.95'),('coco95_missed','COCO95 FN'),('coco95_missed_within_tolerance','COCO95 FN 중 허용 픽셀 이내'),('coco95_missed_without_iou50_match','COCO95 FN 중 IoU50 미매칭')]])
    table('픽셀 오차 구간별 개수 (고정 IoU50 매칭 상자)',precision['pixels'],[('model','모델'),('max_edge_bucket','최대 경계오차(px)'),('matched_count','전체 매칭'),('fixed_iou95_failure_count','IoU<.95')])
    table('실제 COCO IoU별 AP 및 전체 저장 점수에서의 매칭',precision['thresholds'],[('model','모델'),('iou','IoU'),('ap','AP'),('gt','GT'),('tp','TP'),('fp','FP'),('fn','FN'),('precision_all_scores','P (전체 저장 점수)'),('recall_all_scores','R (전체 저장 점수)')])
    parts.append('<p class="muted">COCO AP는 점수 순서와 보간된 정밀도·재현율에 의존합니다. TP/FP/FN은 전체 저장 예측을 사용한 끝점의 수치이며 AP나 최적 F1 지점의 P/R과 동일하지 않습니다. COCO 평가 대상은 GT가 존재하는 클래스이며 이미지·클래스별 최대 100개 탐지를 사용합니다. 클래스별 (1−AP)/클래스 수는 평균 점수의 손실 기여도이며 개별 객체의 정확한 AP 손실량은 아닙니다.</p>')
    for name,meta in s['ap_metadata'].items():
        if meta is not None:
            parts.append(f'<p>{esc(name)}: 평가 클래스 {meta["evaluated_categories"]}종 · 정답 없는 클래스의 별도 예측 {meta["absent_category_predictions"]}개 (COCO 평균 제외)</p>')
    fp_priority=[]
    for model in s['geometry']:
        group=[r for r in precision['false_positives'] if r['model']==model and r['before_last_tp'] is True]
        fp_priority.extend(sorted(group,key=lambda r:(-r['score'],r['iou_threshold'],r['image'],r['pred_number']))[:20])
    table('정답 예측보다 먼저 등장하는 실제 COCO FP (모델별 최대 20건)',fp_priority,[('model','모델'),('iou_threshold','평가 IoU'),('image','사진'),('category_id','예측 약 ID'),('pred_number','예측 번호'),('score','conf'),('class_rank','클래스 내 순위'),('last_tp_rank','마지막 TP 순위'),('nearest_same_iou','같은 클래스 최대 IoU'),('nearest_gt_iou','전체 GT 최대 IoU')])
    parts.append('<p class="muted">높은 순위의 FP는 AP 손실 후보입니다. 보간 및 다른 예측과의 상호작용 때문에 이 표의 FP 각각이 AP를 낮췄다고 단정할 수 없습니다. IoU50/95의 모든 FP(낮은 점수 포함)는 coco_fp50_95.csv에 저장됩니다.</p>')
    table('경계별 방향 편향 (signed)',precision['edges'],[('model','모델'),('coordinate','좌표'),('n','개수'),('mean_signed_px','평균 부호오차(px)'),('median_signed_px','중앙값(px)'),('mean_abs_px','평균 절대오차(px)'),('p95_abs_px','P95 절대오차(px)'),('positive','양수'),('negative','음수'),('zero','0')])
    table('객체 크기별 비교 (GT 짧은 변 기준, px)',precision['sizes'],[('model','모델'),('size_bin','짧은 변'),('gt_count','GT'),('matched_count','매칭'),('mean_iou','평균 IoU'),('p95_max_abs_edge_px','P95 최대경계(px)'),('coco95_missed','COCO95 FN')])
    worst=[]
    for model in s['geometry']:
        group=[r for r in precision['classes'] if r['model']==model]
        worst.extend(sorted(
            group,
            key=lambda r: (
                r['map75_95'] if r['map75_95'] is not None else 2,
                -(r['mean_max_abs_edge_px'] or 0),
                r['category_id']
            )
        )[:20])
    table('클래스별 개선 우선순위 (mAP75–95 기준, 모델별 최대 20종)',worst,[
        ('model','모델'),
        ('category_id','원본 약 ID'),
        ('gt_count','GT'),
        ('map75_95','mAP75–95'),
        ('map50_95','mAP50–95 참고'),
        ('ap75','AP75'),
        ('ap95','AP95'),
        ('map75_95_loss_contribution','mAP75–95 손실 기여'),
        ('coco95_missed','COCO95 FN'),
        ('mean_max_abs_edge_px','평균 최대경계(px)')
    ])
    table('동일 GT 모델 쌍 비교 (둘째−첫째)',s['pairwise'],[('first','첫째'),('second','둘째'),('gt_count','전체 GT'),('both_matched','둘 다 매칭'),('mean_iou_delta','평균 IoU 차'),('mean_max_edge_delta_px','평균 최대경계 차(px)'),('second_only_coco95','둘째만 COCO95 통과'),('first_only_coco95','첫째만 통과'),('both_miss_coco95','둘 다 실패')])
    oracle_rows=[]
    for spec in specs:
        name=spec['name']; oracle=s['oracle'].get(name)
        if oracle:
            base=(spec.get('maps') or {}).get('map75_95')
            fixed=oracle['maps']['map75_95']
            oracle_rows.append(dict(model=name,baseline=base,hypothetical=fixed,
                                    delta=fixed-base if base is not None else None,
                                    changed_boxes=oracle['changed_boxes']))
    table('가상 위치 교정 실험 (진단용, 실제 모델 성능 아님)',oracle_rows,[
        ('model','모델'),
        ('baseline','실제 mAP75–95'),
        ('hypothetical','GT 좌표 사용 가상 mAP75–95'),
        ('delta','mAP75–95 가상 차이'),
        ('changed_boxes','좌표 교체 수')
    ])
    parts.append('<p class="muted">같은 클래스의 COCO50 매칭 예측 좌표만 정답으로 바꾼 가상 채점입니다. 점수·클래스·예측 수는 고정합니다. AP 매칭 상호작용이 있어 독립적인 원인 분해가 아니며, 실제 예측/학습/제출에 사용하지 않습니다. 다른 모델이 같은 GT에서 같은 방향으로 틀려도 라벨 오류라는 증거는 아닙니다.</p>')
    if s['charts_error']: parts.append(f'<p class="warn">차트 미생성: {esc(s["charts_error"])}. 숫자/CSV와 확대 PNG는 유지.</p>')
    for uri,caption in precision['charts']:
        parts.append(f'<figure style="margin:18px 0"><figcaption>{esc(caption)}</figcaption><a href="{esc(uri)}" target="_blank" rel="noopener"><img src="{esc(uri)}" loading="lazy" alt="{esc(caption)}" style="max-width:100%;height:auto"></a></figure>')
    parts.append('<p>전체 분석 파일: '+' · '.join(f'<a href="{esc(uri)}">{esc(Path(uri).name)}</a>' for uri in precision['files'])+'</p>')
    parts.append('<p>재분석용 전체 원본 예측: '+' · '.join(f'<a href="model_{i:02d}/predictions.json">{esc(spec["name"])}</a>' for i,spec in enumerate(specs,1))+'</p></div>')
    parts.append('<h2>픽셀 확대 검토 후보 (PNG)</h2><div class="panel"><p>우선순위: COCO95 미매칭, IoU50 미매칭, 픽셀/IoU 오차. 원본 크롭과 GT/예측 중첩, 네 경계 중앙을 최근접 픽셀 확대하여 나란히 표시합니다. 초록 실선 GT · 분홍 점선 예측. 예측 미매칭이면 GT만 표시합니다. 실제 계산은 아래 소수 좌표이며, 확대 그림의 선은 렌더링 시 픽셀로 반올림됩니다.</p><input id="precision-query" type="search" placeholder="사진명, 약 ID, 모델 검색"> <span id="precision-shown"></span>')
    for case in precision['cases']:
        parts.append(f'<section class="precision-case" style="border-top:1px solid #dce3ea;padding:15px 0"><h3>{esc(case["image"])} · GT{case["gt_number"]} · K-{case["category_id"]:06d}</h3><p>COCO95 실패 모델 {case["coco95_missed"]} · 경계 오류 모델 {case["bad_geometry"]} · 미매칭 모델 {case["unmatched"]}</p>')
        rows=[]
        for r,uri in case['panels']:
            rows.append({**r,'gt_coords':', '.join(f'{v:.3f}' for v in r['gt_xyxy']), 'pred_coords':', '.join(f'{v:.3f}' for v in r['pred_xyxy']) if r['pred_xyxy'] is not None else None})
        table('원본 좌표 및 오차',rows,[('model','모델'),('diagnostic_status','기존 진단'),('confidence','conf'),('iou','고정 IoU'),('gt_coords','GT XYXY'),('pred_coords','예측 XYXY'),*[(k,k.replace('_error_px','')+' Δpx') for k in GEOMETRY_KEYS],('max_abs_edge_px','최대 절대오차'),('coco_match95','COCO95 매칭'),('coco_pred95_number','COCO95 예측 번호'),('ap95_miss_reason','COCO95 상태')])
        parts.append('<div class="pics">')
        for r,uri in case['panels']:
            parts.append(f'<figure><figcaption>{esc(r["model"])} · IoU {fmt(r["iou"])}</figcaption><a href="{esc(uri)}" target="_blank" rel="noopener"><img src="{esc(uri)}" loading="lazy" alt="{esc(r["model"])} zoom"></a></figure>')
        parts.append('</div></section>')
    if not precision['cases']: parts.append('<p>지정한 기준에서 확대 후보가 없습니다.</p>')
    parts.append('''</div><script>(function(){const q=document.getElementById('precision-query'),shown=document.getElementById('precision-shown');function f(){let n=0;for(const a of document.querySelectorAll('.precision-case')){const ok=a.textContent.toLowerCase().includes(q.value.trim().toLowerCase());a.style.display=ok?'':'none';n+=ok?1:0;}shown.textContent=n+'개 표시';}q.addEventListener('input',f);f();})();</script>''')
    return '\n'.join(parts)


# ── 보고서: 틀린 사진만 저장하고, 동일 정답 번호로 모델별 결과 연결 ──────
STATUS_KO = {
    "correct": "정답", "localization": "위치 오류", "classification": "분류 오류",
    "classification+localization": "분류+위치 오류", "missed": "미탐지",
    "duplicate": "중복 탐지", "extra_wrong_class": "추가 오분류", "unmatched": "대응 없는 오탐지",
}
KIND_KO = {"common": "동일 객체/영역 공통 오류", "different_objects": "같은 사진·다른 객체 오류",
           "single_model": "한 모델만 오류", "clean": "모두 정답"}
COLORS = {"correct": "#16803d", "localization": "#e18400", "classification": "#d52727",
          "classification+localization": "#d52727", "missed": "#822bd4", "duplicate": "#1269d1",
          "extra_wrong_class": "#1269d1", "unmatched": "#1269d1"}


def write_csv(path, fields, records):
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)


def render_panel(image, boxes, destination):
    """원본 크기를 유지. 색상 및 문자 둘 다 표시하고, 클릭하면 전체 픽셀로 확인 가능."""
    from PIL import ImageDraw, ImageFont
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    font_size = max(13, min(26, round(min(canvas.size) / 54)))
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", font_size)
    except OSError:
        font = ImageFont.load_default()
    line_width = max(2, round(min(canvas.size)/260))
    # 먼저 모든 경계 상자를 그린 뒤 라벨을 그려 다른 상자 선이 글자를 덮지 않게 한다.
    for box, color, label, dashed in boxes:
        x1, y1, x2, y2 = box
        if dashed:
            step = max(8, line_width * 4)
            for x in range(round(x1), round(x2), step):
                draw.line((x, y1, min(x+step/2, x2), y1), fill=color, width=line_width)
                draw.line((x, y2, min(x+step/2, x2), y2), fill=color, width=line_width)
            for y in range(round(y1), round(y2), step):
                draw.line((x1, y, x1, min(y+step/2, y2)), fill=color, width=line_width)
                draw.line((x2, y, x2, min(y+step/2, y2)), fill=color, width=line_width)
        else:
            draw.rectangle(box, outline=color, width=line_width)
    occupied = []
    for box, color, label, _ in boxes:
        x1, y1, _, y2 = box
        left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
        w, h = right-left+8, bottom-top+8
        x = max(0, min(round(x1), canvas.width-w))
        candidates = [round(y1)-h, round(y2)+2, round(y1), round(y1)-2*h]
        candidates += list(range(0, max(1, canvas.height-h), h+2))
        y = max(0, min(round(y1)-h, canvas.height-h))
        for candidate in candidates:
            if 0 <= candidate <= canvas.height-h and all(x+w <= a or x >= c or candidate+h <= b or candidate >= d for a,b,c,d in occupied):
                y = candidate
                break
        occupied.append((x,y,x+w,y+h))
        draw.rectangle((x,y,x+w,y+h), fill=color)
        draw.text((x+4-left,y+4-top), label, font=font, fill="white")
    canvas.save(destination, format="JPEG", quality=92, subsampling=0)


def render_case(row, record, image_dir, serial):
    from PIL import Image
    case_dir = image_dir / f"case_{serial:04d}"
    case_dir.mkdir(parents=True, exist_ok=False)
    with Image.open(row["path"]) as opened:
        image = opened.convert("RGB")
    truth = record["truth"]
    gt_boxes = []
    for gi, g in enumerate(truth):
        affected = len(record["per_gt"][gi]["error_models"])
        color = COLORS["classification"] if affected >= 2 else COLORS["localization"] if affected else COLORS["correct"]
        gt_boxes.append((g["xyxy"], color, f"GT{gi+1} K-{g['category_id']:06d}", False))
    gt_path = case_dir / "ground_truth.jpg"
    render_panel(image, gt_boxes, gt_path)
    panels = [("실제 정답", gt_path)]
    for index, (name, data) in enumerate(record["models"].items(), 1):
        boxes = []
        preds, diag = data["predictions"], data["diagnosis"]
        for gi, result in enumerate(diag["gt"]):
            status = result["status"]
            if result["pred"] is None:
                g = truth[gi]
                boxes.append((g["xyxy"], COLORS["missed"], f"GT{gi+1} MISS K-{g['category_id']:06d}", True))
                continue
            p = preds[result["pred"]]
            suffix = " OK" if status == "correct" else " LOC" if status == "localization" else " CLS+LOC" if "+" in status else " CLS"
            label = f"GT{gi+1} K-{p['category_id']:06d} {p['score']:.2f} IoU {result['iou']:.3f}{suffix}"
            boxes.append((p["xyxy"], COLORS[status], label, False))
        for extra in diag["extras"]:
            p = preds[extra["pred"]]
            label = f"FP{extra['pred']+1} K-{p['category_id']:06d} {p['score']:.2f}"
            boxes.append((p["xyxy"], COLORS[extra["status"]], label, False))
        path = case_dir / f"model_{index:02d}.jpg"
        render_panel(image, boxes, path)
        panels.append((name, path))
    return panels


def summarize(records, model_names, match_iou=0.5):
    from itertools import combinations
    kind_counts = Counter(r["kind"] for r in records)
    model_summary = {name: Counter() for name in model_names}
    pairwise = {(a,b): Counter() for a,b in combinations(model_names, 2)}
    shared_types = Counter()
    class_errors = Counter()
    for r in records:
        for name, data in r["models"].items():
            s = model_summary[name]
            s.update(x["status"] for x in data["diagnosis"]["gt"])
            s["extra_predictions"] += len(data["diagnosis"]["extras"])
            s["error_images"] += name in r["error_models"]
            s["wrong_gt"] += sum(x["status"] != "correct" for x in data["diagnosis"]["gt"])
        for item in r["common_gt"]:
            shared_types.update(item["shared_types"].keys())
            class_errors[item["category_id"]] += 1
        for (a,b), s in pairwise.items():
            da, db = r["models"][a], r["models"][b]
            aa, bb = da["diagnosis"]["gt"], db["diagnosis"]["gt"]
            shared = same_type = same_wrong = 0
            for x,y in zip(aa,bb,strict=True):
                if x["status"] == "correct" or y["status"] == "correct":
                    s["only_first_gt"] += x["status"] != "correct" and y["status"] == "correct"
                    s["only_second_gt"] += y["status"] != "correct" and x["status"] == "correct"
                    continue
                shared += 1
                same_type += bool(error_tags(x["status"]) & error_tags(y["status"]))
                if "classification" in x["status"] and "classification" in y["status"]:
                    same_wrong += da["predictions"][x["pred"]]["category_id"] == db["predictions"][y["pred"]]["category_id"]
            # 다른 모델이 그룹에 추가되어도 이 두 모델의 비교는 변하지 않게 독립적으로 계산한다.
            fp = sum(len(group) == 2 for group in common_extras({a: da, b: db}, match_iou))
            s["same_gt"] += shared
            s["same_type_gt"] += same_type
            s["same_wrong_category_gt"] += same_wrong
            s["shared_fp_regions"] += fp
            s["both_error_images"] += a in r["error_models"] and b in r["error_models"]
            s["shared_error_images"] += bool(shared or fp)
    return dict(images=len(records), gt_objects=sum(len(r["truth"]) for r in records),
                image_kinds={k: kind_counts[k] for k in KIND_KO},
                shared_gt=sum(len(r["common_gt"]) for r in records),
                all_models_wrong_gt=sum(x["all_models_wrong"] for r in records for x in r["common_gt"]),
                shared_fp_regions=sum(len(r["common_fp"]) for r in records),
                model_summary={name: {k: s[k] for k in (*STATUS_KO.keys(), "wrong_gt", "extra_predictions", "error_images") if k not in {"duplicate", "extra_wrong_class", "unmatched"}} for name,s in model_summary.items()},
                pairwise=[dict(first=a,second=b,**{k:s[k] for k in ("same_gt","same_type_gt","same_wrong_category_gt","shared_fp_regions","both_error_images","shared_error_images","only_first_gt","only_second_gt")}) for (a,b),s in pairwise.items()],
                shared_types=dict(shared_types), common_classes=[dict(category_id=k, count=v) for k,v in class_errors.most_common()])


def export_tables(out, records, summary):
    images, errors, common = [], [], []
    for r in records:
        images.append(dict(image=r["name"], kind=r["kind"], error_models=" | ".join(r["error_models"]),
                           shared_gt=len(r["common_gt"]), shared_fp_regions=len(r["common_fp"]), gt_objects=len(r["truth"])))
        for g in r["common_gt"]:
            common.append(dict(image=r["name"], gt_number=g["gt_index"]+1, category_id=g["category_id"],
                               models=" | ".join(g["error_models"]), common_types=json.dumps(g["shared_types"],ensure_ascii=False),
                               same_wrong_categories=json.dumps(g["same_wrong_categories"],ensure_ascii=False), all_models_wrong=g["all_models_wrong"]))
        for name,d in r["models"].items():
            for gi,x in enumerate(d["diagnosis"]["gt"]):
                if x["status"] == "correct":
                    continue
                p = d["predictions"][x["pred"]] if x["pred"] is not None else None
                errors.append(dict(image=r["name"], model=name, status=x["status"], gt_number=gi+1,
                                   gt_category_id=r["truth"][gi]["category_id"], pred_category_id=p["category_id"] if p else None,
                                   confidence=p["score"] if p else None, iou=x["iou"], gt_xyxy=json.dumps(r["truth"][gi]["xyxy"]),
                                   pred_xyxy=json.dumps(p["xyxy"]) if p else None))
            for x in d["diagnosis"]["extras"]:
                p = d["predictions"][x["pred"]]
                gi = x["nearest_gt"]
                # 가까운 정답이 있더라도 대응에 성공한 객체가 아니라 참고용이라는 점을 status로 구별한다.
                errors.append(dict(image=r["name"], model=name, status=x["status"], gt_number=gi+1 if gi is not None else None,
                                   gt_category_id=r["truth"][gi]["category_id"] if gi is not None else None,
                                   pred_category_id=p["category_id"], confidence=p["score"], iou=x["iou"],
                                   gt_xyxy=json.dumps(r["truth"][gi]["xyxy"]) if gi is not None else None, pred_xyxy=json.dumps(p["xyxy"])))
    write_csv(out/"image_summary.csv", ["image","kind","error_models","shared_gt","shared_fp_regions","gt_objects"], images)
    write_csv(out/"object_errors.csv", ["image","model","status","gt_number","gt_category_id","pred_category_id","confidence","iou","gt_xyxy","pred_xyxy"], errors)
    write_csv(out/"common_objects.csv", ["image","gt_number","category_id","models","common_types","same_wrong_categories","all_models_wrong"], common)
    write_csv(out/"pairwise.csv", ["first","second","same_gt","same_type_gt","same_wrong_category_gt","shared_fp_regions","both_error_images","shared_error_images","only_first_gt","only_second_gt"], summary["pairwise"])
    save_json(out/"diagnosis.json", records)
    save_json(out/"summary.json", summary)


def esc(value):
    return html.escape(str(value), quote=True)


def format_map(value):
    return "미계산" if value is None else f"{value:.6f}"


def model_comparison_html(models, summary):
    """새 보고서와 기존 보고서 갱신에서 동일한 모델별 비교표를 사용한다."""
    sections = ['<h2>모델별 비교</h2><div class="panel scroll"><table><thead><tr><th>모델</th><th>재계산 mAP50–95</th><th>mAP75–95</th><th>mAP50</th><th>정답 객체</th><th>오류 객체</th><th>분류</th><th>위치</th><th>분류+위치</th><th>미탐지</th><th>추가 예측</th><th>오류 사진</th></tr></thead><tbody>']
    for model in models:
        name = model["name"]
        vals = summary["model_summary"][name]
        maps = model.get("recalculated_map") or {}
        sections.append(f'<tr><td>{esc(name)}</td><td>{format_map(maps.get("map50_95"))}</td><td>{format_map(maps.get("map75_95"))}</td><td>{format_map(maps.get("map50"))}</td>' + ''.join(f'<td>{vals[k]:,}</td>' for k in ("correct","wrong_gt","classification","localization","classification+localization","missed","extra_predictions","error_images"))+'</tr>')
    sections.append('</tbody></table><p class="muted">mAP는 선택한 후처리 이후의 전체 예측으로 COCO 방식 재계산합니다. mAP75–95는 IoU 0.75~0.95 (0.05 간격)의 5개 기준 평균입니다. 오른쪽 오류 개수는 지정된 신뢰도·IoU 기준의 진단 결과이며, mAP 점수의 직접적인 오답 개수가 아닙니다. 분류·위치·분류+위치는 서로 중복 집계하지 않습니다. 추가 예측은 정답에 대응하지 못한 별도의 예측입니다.</p></div>')
    return '\n'.join(sections)


def resolve_report_folder(path=None, out_base=Path("error_analysis")):
    """기존 결과 폴더 또는 index.html을 찾는다. 경로 생략 시 최신 완료 보고서."""
    if path is None:
        root = Path(out_base).expanduser().resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"오류 분석 결과 폴더가 없습니다: {root}")
        candidates = [p for p in root.iterdir() if p.is_dir() and
                      (p / "index.html").is_file() and (p / "summary.json").is_file()]
        if not candidates:
            raise FileNotFoundError(f"완료된 보고서가 없습니다: {root}")
        folder = max(candidates, key=lambda p: p.name)
    else:
        folder = Path(path).expanduser().resolve()
        if folder.is_file() and folder.name == "index.html":
            folder = folder.parent
    if not (folder / "index.html").is_file():
        raise FileNotFoundError(f"보고서 HTML이 없습니다: {folder / 'index.html'}")
    return folder


def refresh_report(path=None, out_base=Path("error_analysis")):
    """저장된 summary.json으로 기존 HTML의 모델별 비교표만 갱신한다."""
    from tempfile import NamedTemporaryFile
    folder = resolve_report_folder(path, out_base)
    report_path = folder / "index.html"
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8-sig"))
    models = summary["models"]
    if not isinstance(models, list) or not models:
        raise ValueError("summary.json에 모델별 결과가 없습니다.")
    page = report_path.read_text(encoding="utf-8")
    first, following = '<h2>모델별 비교</h2>', '<h2>모델 두 개씩 공통 오류 비교</h2>'
    if page.count(first) != 1 or page.count(following) != 1 or page.index(first) >= page.index(following):
        raise ValueError("기존 오류 분석 HTML의 표 구조가 다릅니다. 원본 보고서는 변경하지 않습니다.")
    updated = page[:page.index(first)] + model_comparison_html(models, summary) + "\n" + page[page.index(following):]
    if updated != page:
        temporary = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=folder,
                                    prefix=".report-", suffix=".tmp", delete=False) as file:
                temporary = Path(file.name)
                file.write(updated)
            temporary.chmod(report_path.stat().st_mode & 0o777)
            temporary.replace(report_path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    missing = [m["name"] for m in models if (m.get("recalculated_map") or {}).get("map75_95") is None]
    if missing:
        print(f"mAP75–95 저장값 없음 (미계산 표시): {', '.join(missing)}", flush=True)
    print(f"보고서 갱신 완료 (재추론 없음): {report_path}", flush=True)
    return report_path


def report_assets(folder):
    """HTML이 참조하는 파일을 검사한다. 압축 후에도 같은 상대 경로를 유지한다."""
    from html.parser import HTMLParser
    from urllib.parse import urlsplit, unquote

    class AssetParser(HTMLParser):
        def __init__(self):
            super().__init__(convert_charrefs=True)
            self.links = []

        def handle_starttag(self, tag, attrs):
            # 이 보고서의 사진과 클릭 가능한 사진/CSV/JSON 링크를 모두 수집한다.
            key = {"img": "src", "a": "href", "script": "src", "link": "href"}.get(tag)
            if key:
                value = dict(attrs).get(key)
                if value:
                    self.links.append((tag, value))

    folder = Path(folder).resolve()
    parser = AssetParser()
    parser.feed((folder / "index.html").read_text(encoding="utf-8-sig"))
    parser.close()
    assets = {Path("index.html")}
    for tag, uri in parser.links:
        parts = urlsplit(uri)
        if tag == "img" and parts.scheme == "data":
            continue  # HTML 내장 이미지는 이미 포함되어 있다.
        if parts.scheme or parts.netloc or parts.path.startswith("/"):
            raise ValueError(f"오프라인 ZIP으로 옮길 수 없는 외부/절대 경로: {uri}")
        if not parts.path:
            continue  # 같은 HTML의 앵커 링크
        relative = Path(unquote(parts.path))
        if relative.is_absolute() or ".." in relative.parts or "\\" in str(relative):
            raise ValueError(f"보고서 내부 상대 경로가 아닙니다: {uri}")
        source = folder / relative
        if not source.resolve().is_relative_to(folder) or not source.is_file():
            raise FileNotFoundError(f"보고서 참조 파일이 없거나 결과 폴더 밖에 있습니다: {source}")
        assets.add(relative)
    # HTML에 직접 링크되지 않아도 데이터 분할 검사 결과는 함께 보존한다.
    audit = folder / "dataset_audit.json"
    if audit.is_file():
        if not audit.resolve().is_relative_to(folder):
            raise ValueError(f"보고서 밖의 데이터 검사 파일: {audit}")
        assets.add(Path(audit.name))
    return sorted(assets, key=lambda p: p.as_posix())


def zip_report(path=None, out_base=Path("error_analysis")):
    """HTML과 모든 연결 파일을 ZIP으로 복사한다. 모델/데이터/기존 보고서는 수정하지 않는다."""
    from tempfile import NamedTemporaryFile
    from zipfile import ZipFile, ZIP_DEFLATED

    folder = resolve_report_folder(path, out_base)
    assets = report_assets(folder)  # 누락된 사진이 있으면 불완전한 ZIP을 만들지 않는다.
    archive = folder.with_name(folder.name + ".zip")
    temporary = None
    try:
        # ZIP은 보고서 폴더 바깥에 만든다. 같은 보고서를 다시 압축해도 ZIP 자체가 포함되지 않는다.
        with NamedTemporaryFile(dir=folder.parent, prefix=".report-", suffix=".zip", delete=False) as file:
            temporary = Path(file.name)
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=6, allowZip64=True) as bundle:
            for relative in assets:
                bundle.write(folder / relative, arcname=relative.as_posix())
        # 파일 목록과 CRC를 검사한 완성 ZIP만 최종 이름으로 교체한다.
        with ZipFile(temporary, "r") as bundle:
            if set(bundle.namelist()) != {p.as_posix() for p in assets}:
                raise RuntimeError("ZIP 파일 목록이 보고서의 참조 파일 목록과 다릅니다.")
            damaged = bundle.testzip()
            if damaged is not None:
                raise RuntimeError(f"ZIP 파일 무결성 검사 실패: {damaged}")
        temporary.replace(archive)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    image_count = sum(p.suffix.lower() in IMAGE_EXTENSIONS for p in assets)
    print(f"ZIP 보고서 저장 | 사진 {image_count:,}개 / 파일 {len(assets):,}개 / {archive.stat().st_size / 2**20:.2f} MiB", flush=True)
    print(f"ZIP 보고서: {archive}", flush=True)
    return archive


def report_html(out, records, rows, specs, summary, args, audit, precision=None):
    image_dir = out / "images"
    image_dir.mkdir()
    model_names = [s["name"] for s in specs]
    counts = summary["image_kinds"]
    sections = ["""<!doctype html><html lang="ko"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>알약 검증 오류 분석</title><style>
*{box-sizing:border-box}body{margin:0;background:#f4f6f8;color:#19232e;font:15px/1.6 system-ui,sans-serif}main{max-width:1600px;margin:auto;padding:28px 22px 70px}h1{font-size:30px;margin:0 0 6px}h2{font-size:21px;margin:30px 0 10px}h3{font-size:17px;overflow-wrap:anywhere;margin:0 0 8px}p{margin:6px 0}.muted{color:#526274}.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:10px;margin:20px 0}.stat,.panel,article{background:#fff;border:1px solid #dce3ea;border-radius:10px;padding:15px}.stat b{font-size:27px;display:block;font-variant-numeric:tabular-nums}.stat span{font-size:13px;color:#526274}.scroll{overflow:auto}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}th,td{border-bottom:1px solid #e2e8ef;padding:8px;text-align:right;white-space:nowrap}th:first-child,td:first-child{text-align:left}th{background:#edf2f7;font-size:13px}a{color:#075d9c}code{overflow-wrap:anywhere;white-space:normal}.filters{display:flex;flex-wrap:wrap;gap:10px;align-items:center;position:sticky;top:0;background:#f4f6f8;padding:12px 0;z-index:5}select,input{font:inherit;border:1px solid #b5c2cf;border-radius:6px;background:white;padding:8px 10px}article{margin:14px 0}.pics{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,270px),1fr));gap:12px;align-items:start}figure{margin:0;min-width:0}figure img{display:block;width:100%;height:auto;border:1px solid #e0e5ec;border-radius:4px}figcaption{font-weight:600;margin:0 0 5px;overflow-wrap:anywhere}.legend{display:flex;gap:14px;flex-wrap:wrap}.legend span:before{content:'';display:inline-block;width:10px;height:10px;background:var(--c);margin-right:5px;border-radius:2px}.tag{font-size:13px;font-weight:600;color:#9e2424}.details{margin:10px 0}.details summary{cursor:pointer}.warn{color:#9e2424}article[hidden]{display:none}small{color:#526274} @media(max-width:650px){main{padding:16px 10px}.pics{grid-template-columns:1fr 1fr}.pics figure:first-child{grid-column:1/-1}.filters{position:static}}
</style></head><body><main><h1>검증 데이터 · 다중 모델 오류 분석</h1><p class="muted">같은 정답 객체를 기준으로 각 모델의 분류·위치·미탐지·추가 예측을 비교합니다. 검증용 분석이며 제출용 테스트 데이터 및 정답은 사용하지 않습니다.</p>"""]
    if any(not s["verified"] for s in specs):
        sections.append('<p class="warn"><b>주의:</b> 학습 분할 출처가 확인되지 않은 모델이 포함되어 있습니다. 독립 검증 성능이라고 단정하지 마세요.</p>')
    sections.append(f'<p>데이터 ID <code>{esc(audit["dataset_id"][:16])}</code> · 분할 ID <code>{esc(audit["split_id"][:16])}</code> · 진단 기준: 신뢰도 ≥ {args.conf:g}, 같은 클래스 및 IoU ≥ {args.iou:g}이면 정답, 객체 대응 최소 IoU {args.match_iou:g}.</p>')
    sections.append('<div class="stats">')
    for label,val in (("검증 사진",summary["images"]),("정답 객체",summary["gt_objects"]),("공통 오류 사진",counts["common"]),
                      ("공통 오류 정답 객체",summary["shared_gt"]),("공통 오탐지 영역",summary["shared_fp_regions"]),("전 모델 정답 사진",counts["clean"])):
        sections.append(f'<div class="stat"><b>{val:,}</b><span>{esc(label)}</span></div>')
    sections.append('</div>' + model_comparison_html(
        [dict(name=s["name"], recalculated_map=s.get("maps")) for s in specs], summary))
    sections.append('<h2>모델 두 개씩 공통 오류 비교</h2><div class="panel scroll"><table><thead><tr><th>모델 쌍</th><th>동일 GT 오류</th><th>동일 오류 유형</th><th>동일 잘못된 종류</th><th>공통 오탐 영역</th><th>공통 오류 사진</th><th>첫 모델만 틀린 GT</th><th>둘째 모델만 틀린 GT</th></tr></thead><tbody>')
    for p in summary["pairwise"]:
        sections.append(f'<tr><td>{esc(p["first"])} ↔ {esc(p["second"])}</td>'+''.join(f'<td>{p[k]:,}</td>' for k in ("same_gt","same_type_gt","same_wrong_category_gt","shared_fp_regions","shared_error_images","only_first_gt","only_second_gt"))+'</tr>')
    sections.append('</tbody></table><p class="muted">공통 GT 오류는 두 모델이 동일한 정답 객체 번호에서 실패한 경우입니다. 공통 오탐지는 남은 예측들의 영역이 겹치는 경우입니다. 동일 사진에 서로 다른 오류만 있는 경우는 별도로 구분합니다.</p></div>')
    sections.append('<h2>반복되는 공통 오류 알약 종류</h2><div class="panel scroll"><table><thead><tr><th>원본 약 번호</th><th>공통 오류 GT 수</th></tr></thead><tbody>')
    for c in summary["common_classes"]:
        sections.append(f'<tr><td>K-{c["category_id"]:06d}</td><td>{c["count"]}</td></tr>')
    if not summary["common_classes"]:
        sections.append('<tr><td colspan="2">공통 오류 정답 객체 없음</td></tr>')
    sections.append('</tbody></table></div>')
    if precision is not None:
        sections.append(precision_html(precision, specs))
    sections.append('<h2>오류 사진만 보기</h2>')
    sections.append('<div class="legend">'+''.join(f'<span style="--c:{COLORS[k]}">{esc(label)}</span>' for k,label in (("correct","정답"),("classification","분류 오류 / GT 공통 오류"),("localization","위치 오류 / GT 한 모델 오류"),("missed","미탐지 (점선은 GT 위치)"),("unmatched","추가 예측")))+'</div>')
    sections.append('<p class="muted">GT1, GT2…는 사진 안 정답 객체 번호입니다. K- 뒤 숫자는 원본 약 ID, 예측 라벨에는 신뢰도와 IoU가 표시됩니다. 사진을 클릭하면 원본 크기의 주석 이미지를 새 탭에서 확인할 수 있습니다.</p>')
    sections.append(f'<div class="filters"><label>오류 구분 <select id="kind"><option value="all">전체 오류 ({sum(counts[k] for k in KIND_KO if k != "clean")})</option>')
    for kind in ("common","different_objects","single_model"):
        sections.append(f'<option value="{kind}">{esc(KIND_KO[kind])} ({counts[kind]})</option>')
    sections.append('</select></label><label>모델 <select id="model"><option value="all">전체 모델</option>')
    for i,name in enumerate(model_names):
        sections.append(f'<option value="{i}">{esc(name)}</option>')
    sections.append('</select></label><label>오류 유형 <select id="etype"><option value="all">전체 유형</option>')
    for tag in ("classification","localization","missed","extra"):
        sections.append(f'<option value="{tag}">{esc(STATUS_KO.get(tag,"추가 예측"))}</option>')
    sections.append('</select></label><input id="query" type="search" placeholder="사진명 / 원본 약 ID 검색"><span id="shown"></span></div>')
    cases = sorted((r for r in records if r["kind"] != "clean"), key=lambda r: (0 if r["kind"] == "common" else 1 if r["kind"] == "different_objects" else 2,-len(r["common_gt"]),-len(r["common_fp"]),r["name"]))
    row_lookup = {r["name"]:r for r in rows}
    for serial,r in enumerate(cases, 1):
        panels = render_case(row_lookup[r["name"]], r, image_dir, serial)
        model_filter = ','.join(str(model_names.index(n)) for n in r["error_models"])
        types = set()
        model_types = {}
        for n,d in r["models"].items():
            tags = {tag for g in d["diagnosis"]["gt"] for tag in error_tags(g["status"])}
            if d["diagnosis"]["extras"]:
                tags.add("extra")
            model_types[str(model_names.index(n))] = sorted(tags)
            types.update(tags)
        sections.append(f'<article data-kind="{r["kind"]}" data-models="{model_filter}" data-types="{",".join(sorted(types))}" data-model-types="{esc(json.dumps(model_types))}"><h3>{serial}. {esc(r["name"])}</h3><p class="tag">{esc(KIND_KO[r["kind"]])} · 공통 GT {len(r["common_gt"])}개 · 공통 오탐 영역 {len(r["common_fp"])}개</p><p>오류 모델: {esc(" / ".join(r["error_models"]))}</p><div class="pics">')
        for label,path in panels:
            uri = path.relative_to(out).as_posix()
            sections.append(f'<figure><figcaption>{esc(label)}</figcaption><a href="{uri}" target="_blank" rel="noopener"><img src="{uri}" loading="lazy" alt="{esc(label)}"></a></figure>')
        sections.append('</div><div class="details"><details open><summary>객체별 정답 및 예측 비교</summary><div class="scroll"><table><thead><tr><th>GT</th><th>정답 약 ID</th>'+''.join(f'<th>{esc(n)}</th>' for n in model_names)+'</tr></thead><tbody>')
        for gi,g in enumerate(r["truth"]):
            sections.append(f'<tr><td>GT{gi+1}</td><td>K-{g["category_id"]:06d}</td>')
            for name,d in r["models"].items():
                x = d["diagnosis"]["gt"][gi]
                if x["pred"] is None:
                    desc = "미탐지"
                else:
                    p = d["predictions"][x["pred"]]
                    desc = f"{STATUS_KO[x['status']]} · K-{p['category_id']:06d} · conf {p['score']:.4f} · IoU {x['iou']:.4f}"
                sections.append(f'<td style="color:{COLORS[x["status"]]}">{esc(desc)}</td>')
            sections.append('</tr>')
        sections.append('</tbody></table></div>')
        for name,d in r["models"].items():
            for x in d["diagnosis"]["extras"]:
                p = d["predictions"][x["pred"]]
                sections.append(f'<p>{esc(name)} · FP{x["pred"]+1} · {esc(STATUS_KO[x["status"]])} · K-{p["category_id"]:06d} · conf {p["score"]:.4f} · 가장 가까운 GT IoU {x["iou"]:.4f}</p>')
        for g in r["common_gt"]:
            shared = ', '.join(f'{STATUS_KO.get(k,k)} {v}개 모델' for k,v in g["shared_types"].items()) or "서로 다른 오류 유형"
            wrong = ', '.join(f'K-{k:06d} ({v}개 모델)' for k,v in g["same_wrong_categories"].items())
            sections.append(f'<p><b>공통 GT{g["gt_index"]+1}</b> · {esc(shared)}'+(f' · 동일 오분류 {esc(wrong)}' if wrong else '')+'</p>')
        for group in r["common_fp"]:
            members = ' / '.join(f'{m["model"]}: K-{m["category_id"]:06d}' for m in group)
            sections.append(f'<p><b>공통 오탐지 영역:</b> {esc(members)}</p>')
        sections.append('</details></div></article>')
    if not cases:
        sections.append('<p>지정된 진단 기준에서 모든 검증 사진이 정답입니다. 더 엄격한 IoU 기준 또는 낮은 신뢰도 기준으로 다시 확인할 수 있습니다.</p>')
    sections.append('<h2>실행 설정 / 원본 파일</h2><div class="panel">')
    sections.append('<p>기본은 모델 자체 후처리만 사용합니다. 추가 NMS는 명시한 YOLO에만 적용합니다. 저장 예측은 당시 후처리를 유지합니다. 저장 mAP와 재계산 mAP는 추론 설정이 다르면 직접 재현값이 아닙니다.</p>')
    for s in specs:
        sections.append(f'<p><b>{esc(s["name"])}</b> · {esc(s["family"])} · 데이터/분할 기록 {"일치" if s["verified"] else "미확인"} · 저장된 최고점 {format_map(s["saved_map"])} · 원본 추론 conf {esc(s.get("floor"))}</p><p><code>{esc(s["weight"])}</code></p><p><small>{esc(s.get("settings",{}))} · SHA256 {esc(s.get("sha256") or "디렉터리/미기록")}</small></p>')
        if s.get("source_weight"):
            sections.append(f'<p><small>예측 출처 가중치: {esc(s["source_weight"])} · SHA256 {esc(s.get("source_weight_sha256") or "미기록")} · 실제 파일 대조 {"확인" if s.get("source_weight_verified") else "미확인 (캐시 메타데이터)"}</small></p>')
    sections.append('<p><a href="image_summary.csv">사진별 CSV</a> · <a href="object_errors.csv">객체 오류 CSV</a> · <a href="common_objects.csv">공통 객체 CSV</a> · <a href="pairwise.csv">모델 쌍 CSV</a> · <a href="summary.json">요약 JSON</a> · <a href="diagnosis.json">세부 진단 JSON</a></p></div>')
    sections.append('''<script>function update(){const k=document.getElementById('kind').value,m=document.getElementById('model').value,e=document.getElementById('etype').value,q=document.getElementById('query').value.trim().toLowerCase();let n=0;for(const a of document.querySelectorAll('article')){const ok=(k==='all'||a.dataset.kind===k)&&(m==='all'||a.dataset.models.split(',').includes(m))&&(e==='all'||(m==='all'?a.dataset.types.split(','):JSON.parse(a.dataset.modelTypes)[m]||[]).includes(e))&&(!q||a.textContent.toLowerCase().includes(q));a.hidden=!ok;if(ok)n++;}document.getElementById('shown').textContent=n+'장 표시';}for(const id of ['kind','model','etype','query'])document.getElementById(id).addEventListener('input',update);update();</script></main></body></html>''')
    (out/"index.html").write_text('\n'.join(sections), encoding="utf-8")


# ── 실행 진입점 ────────────────────────────────────────────────────
def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""예시 (프로젝트 루트에서 실행):
  .venv/bin/python pill_error_analysis.py
  .venv/bin/python pill_error_analysis.py --all-models --device cuda:0
  .venv/bin/python pill_error_analysis.py --list-models
  .venv/bin/python pill_error_analysis.py --refresh-report
  .venv/bin/python pill_error_analysis.py --refresh-report error_analysis/실행폴더
  .venv/bin/python pill_error_analysis.py --zip-report
  .venv/bin/python pill_error_analysis.py --zip-report error_analysis/실행폴더
  .venv/bin/python pill_error_analysis.py --model yolo=실행폴더 --model rcnn=실행폴더 --model yolo2=다른_best.pt
  .venv/bin/python pill_error_analysis.py --model 팀원A=실행폴더 --adapter 팀원A=custom_adapter.py
  .venv/bin/python pill_error_analysis.py --predictions A=예측A.json --predictions B=예측B.json
  .venv/bin/python pill_error_analysis.py --self-test

직접 지원: 현재 팀 YOLO Ultralytics detect .pt와 Faster R-CNN MobileNetV3-Large FPN state_dict.
다른 아키텍처: --model 이름=경로 --adapter 이름=로컬.py 또는 --predictions 이름=공통형식.json.
정확한 어댑터 계약은 파일의 predict_adapter() 주석 및 도움말 아래 참고.
""")
    parser.add_argument("--dataset-dir", type=Path, default=Path("datasets"), help="팀 확장 데이터 묶음 (기본 ./datasets)")
    parser.add_argument("--split-csv", type=Path, help="팀 분할 CSV 직접 지정")
    parser.add_argument("--runs-dir", action="append", default=[], help="자동 탐색 루트, 여러 번 지정 가능 (기본 runs_combined)")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--all-models", action="store_true", help="각 모델 이름별 저장 최고점 1개씩 자동 선택")
    group.add_argument("--all-runs", action="store_true", help="같은 데이터/분할의 완료 실험 전부 비교 (동일 모델명 포함)")
    group.add_argument("--model", action="append", default=[], metavar="[이름=]실행폴더|.pt", help="사용할 모델을 여러 번 지정. 자동 선택 대신 지정 모델 사용")
    group.add_argument("--list-models", action="store_true", help="같은 데이터 분할의 완료 모델 목록만 출력")
    group.add_argument("--refresh-report", type=Path, nargs="?", const=True, metavar="보고서폴더|index.html",
                       help="기존 HTML 모델 비교표 갱신 후 ZIP 생성 (경로 생략 시 --out의 최근 보고서, 재추론 없음)")
    group.add_argument("--zip-report", type=Path, nargs="?", const=True, metavar="보고서폴더|index.html",
                       help="기존 보고서를 이미지·CSV/JSON과 함께 ZIP으로 복사 (경로 생략 시 --out의 최근 보고서, 재추론 없음)")
    parser.add_argument("--adapter", action="append", default=[], metavar="이름=파일.py", help="다른 아키텍처용 사용자 정의 추론 어댑터")
    parser.add_argument("--predictions", action="append", default=[], metavar="이름=predictions.json", help="다른 모델의 저장 예측 추가 (GPU 재추론 없이 분석)")
    parser.add_argument("--allow-unverified", action="store_true", help="학습 데이터/분할 식별값 누락 모델을 명시적으로 허용 (알려진 불일치는 허용하지 않음)")
    parser.add_argument("--device", default="auto", help="auto(CUDA 우선), cuda:0, cpu, mps")
    parser.add_argument("--batch-size", type=int, help="추론 배치만 변경. 기본은 각 실행의 저장 배치")
    parser.add_argument("--image-size", type=int, help="설정 파일 없는 단독 YOLO .pt의 입력 긴 변. 저장 설정이 있으면 저장값 사용")
    parser.add_argument("--conf", type=float, default=.25, help="오류 진단에 사용할 신뢰도 기준 (기본 0.25, mAP 재계산에는 적용 안 함)")
    parser.add_argument("--iou", type=float, default=.95, help="정답으로 인정할 IoU 기준 (기본 0.95)")
    parser.add_argument("--match-iou", type=float, default=.50, help="동일 객체/오탐 영역 대응에 사용할 최소 IoU (기본 0.50)")
    parser.add_argument("--expected-val", type=int, default=333, help="예상 검증 사진 수 (기본 333, 0이면 수 제한 해제, 분할 검증은 유지)")
    parser.add_argument("--out", type=Path, default=Path("error_analysis"), help="새 결과 폴더를 만들 상위 경로")
    parser.add_argument("--no-map", action="store_true", help="COCO mAP/AP 및 가상 교정 채점 생략 (픽셀·오류 진단은 수행)")
    parser.add_argument("--use-cached-predictions", action="store_true", help="선택된 실행의 validation_predictions.json 사용. best SHA256/데이터 확인, 캐시 누락은 중단")
    parser.add_argument("--precision-top", type=int, default=60, help="픽셀 확대 후보 GT 최대 수 (기본 60, 0이면 전부; CSV에는 전체 GT)")
    parser.add_argument("--pixel-tolerance", type=float, default=2.0, help="확대 후보 및 경계 오차 집계의 최대 허용 픽셀 (기본 2.0)")
    parser.add_argument("--zoom", type=int, default=6, help="네 경계 원본 픽셀 확대 배율 (2~12, 기본 6)")
    parser.add_argument("--no-oracle", action="store_true", help="GT 좌표만 교체하는 진단 전용 가상 COCO 평가 생략")
    parser.add_argument("--skip-precision", action="store_true", help="정밀 위치 분석 생략, 기존 오류 분석만 실행")
    add_post_nms_options(parser)
    parser.add_argument("--self-test", action="store_true", help="합성 데이터로 객체 매칭과 보고서 생성 자체 테스트")
    args = parser.parse_args(argv)
    if not (0 <= args.conf < 1 and 0 < args.match_iou <= args.iou <= 1):
        parser.error("0<=conf<1, 0<match-iou<=iou<=1 이어야 합니다.")
    if args.post_nms_iou is not None and not 0 < args.post_nms_iou <= 1:
        parser.error("추가 NMS IoU는 (0,1]")
    if args.expected_val < 0 or any(v is not None and v < 1 for v in (args.batch_size,args.image_size)):
        parser.error("expected-val은 0 이상, batch-size와 image-size는 양의 정수여야 합니다.")
    if args.precision_top < 0 or not math.isfinite(args.pixel_tolerance) or args.pixel_tolerance < 0 or not 2 <= args.zoom <= 12:
        parser.error("precision-top/픽셀 허용값은 0 이상, zoom은 2~12여야 합니다.")
    if args.use_cached_predictions and (args.adapter or args.post_nms_iou is not None or args.use_saved_post_nms or args.no_post_nms or args.image_size is not None or args.batch_size is not None):
        parser.error("캐시 사용 시 추론/후처리 설정을 변경하거나 어댑터를 함께 사용할 수 없습니다.")
    return args


def main(argv=None):
    args = arguments(argv)
    if args.self_test:
        self_test()
        precision_self_test()
        return
    if args.refresh_report is not None:
        report = refresh_report(None if args.refresh_report is True else args.refresh_report, args.out)
        zip_report(report)
        return
    if args.zip_report is not None:
        zip_report(None if args.zip_report is True else args.zip_report, args.out)
        return
    root = args.dataset_dir.expanduser().resolve()
    out_base = args.out.expanduser().resolve()
    if out_base == root or out_base.is_relative_to(root):
        raise ValueError("결과는 데이터 폴더 밖에 저장해야 합니다.")
    print("팀 데이터 분할·번호표·사진·라벨 식별값 검사 중 (추론은 val만 수행)", flush=True)
    names, audit, photo_rows = inspect_bundle(root, args.split_csv)
    rows = photo_rows["val"]
    if not rows or len({r["name"] for r in rows}) != len(rows) or not audit["splits"]["val"]["objects"]:
        raise ValueError("검증 이미지/정답이 없거나 검증 파일명이 중복됩니다.")
    if args.expected_val and len(rows) != args.expected_val:
        raise ValueError(f"예상 검증 사진 {args.expected_val}장 / 실제 {len(rows)}장. 데이터 분할을 확인하세요.")
    print(f"검증 {len(rows)}장 / 정답 {audit['splits']['val']['objects']}개 / {len(names)}종 | 데이터 {audit['dataset_id'][:12]} | 분할 {audit['split_id'][:12]}", flush=True)
    specs = choose_specs(args, names, audit)
    if args.list_models:
        return
    if len(specs) < 2:
        print("주의: 선택된 모델이 한 개입니다. 개별 오류만 분석합니다.", flush=True)
    device = select_device(args.device) if any(s["family"] != "predictions" for s in specs) else "cpu"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out = out_base / stamp
    out.mkdir(parents=True, exist_ok=False)
    save_json(out/"dataset_audit.json", audit)
    truth_by_name = {r["name"]:[obj(int(names[cid]),1.0,box) for cid,box in zip(r["labels"],r["boxes"],strict=True)] for r in rows}
    records_data = {r["name"]:{} for r in rows}
    geometry_by_model, details_by_model, oracle_by_model = {}, {}, {}
    print(f"장치 {device} / 선택 모델 {len(specs)}개 / 결과 {out}", flush=True)
    for index,s in enumerate(specs,1):
        print(f"[{index}/{len(specs)}] {s['name']} | {s['weight']}", flush=True)
        sub = out / f"model_{index:02d}"
        sub.mkdir()
        s["sha256"] = digest_file(s["weight"]) if s["weight"].is_file() else None
        try:
            raw = get_predictions(s, rows, names, audit, args, device, sub)
        finally:
            # 모델을 한 번에 하나씩만 GPU에 올린다. 학습 중인 다른 프로세스에는 영향 없음.
            release_device(device)
        detail = None
        if not args.no_map:
            try:
                if args.skip_precision:
                    s["maps"] = team_map(rows,truth_by_name,raw,names)
                else:
                    s["maps"], detail = coco_evaluation(rows,truth_by_name,raw,detailed=True)
                print(f"  팀 검증 mAP50–95 {s['maps']['map50_95']:.6f} / mAP75–95 {s['maps']['map75_95']:.6f} / mAP50 {s['maps']['map50']:.6f}", flush=True)
                # saved_map은 학습 당시 저장된 mAP50–95와의 재현성 확인용이며,
                # 모델 선택·클래스 우선순위·Oracle의 공식 기준은 mAP75–95다.
                if s.get("saved_map") is not None and abs(s["maps"]["map50_95"]-s["saved_map"]) > 1e-6:
                    print("  주의: 저장된 점수와 재평가 점수가 다릅니다. 추론 조건/예측 출처 확인", flush=True)
            except ImportError as error:
                print(f"  mAP 재계산 생략: {error} (오류 분석은 계속)", file=sys.stderr)
        diagnoses = {}
        for r in rows:
            name = r["name"]
            kept = [p for p in raw[name] if p["score"] >= args.conf]
            diagnoses[name] = diagnose(truth_by_name[name],kept,args.match_iou,args.iou)
            records_data[name][s["name"]] = dict(predictions=kept, diagnosis=diagnoses[name])
        if not args.skip_precision:
            print("  전체 정답의 원본 픽셀 경계 오차 및 IoU 매칭 분석", flush=True)
            geometry_by_model[s["name"]] = precision_objects(s["name"],rows,truth_by_name,raw,diagnoses,detail,args)
            details_by_model[s["name"]] = detail
            if detail is not None and not args.no_oracle:
                oracle_by_model[s["name"]] = localization_counterfactual(rows,truth_by_name,raw,geometry_by_model[s["name"]],names)
                print(f"  진단 전용 가상 위치 교정 mAP75–95 {oracle_by_model[s['name']]['maps']['map75_95']:.6f} (실제 점수 아님)", flush=True)
        del raw
    records = [analyze_image(r,truth_by_name[r["name"]],records_data[r["name"]],args) for r in rows]
    summary = summarize(records,[s["name"] for s in specs], args.match_iou)
    summary.update(dataset_id=audit["dataset_id"], split_id=audit["split_id"],
                   conf=args.conf, iou=args.iou, match_iou=args.match_iou, device=device,
                   models=[dict(name=s["name"], family=s["family"], weight=str(s["weight"]), sha256=s.get("sha256"),
                                training_provenance_verified=s["verified"], saved_map50_95=s["saved_map"], recalculated_map=s.get("maps"),
                                 inference_settings=s.get("settings"), raw_conf_threshold=s.get("floor"),
                                 source_weight=s.get("source_weight"), source_weight_sha256=s.get("source_weight_sha256"),
                                 source_family=s.get("source_family"), source_weight_verified=s.get("source_weight_verified",False),
                                 recorded_best_weights_path=s.get("recorded_best_weights_path")) for s in specs])
    precision = None
    # 기존 산출물부터 보존. 정밀 분석에서 실패해도 기본 JSON/CSV는 손실되지 않는다.
    export_tables(out, records, summary)
    if not args.skip_precision:
        print("픽셀 확대 PNG·정밀 CSV·그래프 생성 중", flush=True)
        precision = build_precision_report(out,rows,geometry_by_model,details_by_model,oracle_by_model,specs,args)
        summary["precision_analysis"] = precision["summary"]
        save_json(out/"summary.json",summary)
    print(f"오류 사진 {len(rows)-summary['image_kinds']['clean']}장 시각화 중", flush=True)
    report_html(out, records, rows, specs, summary, args, audit, precision=precision)
    print("\n완료 | 오류 사진",len(rows)-summary["image_kinds"]["clean"],"장 | 공통 오류 사진",summary["image_kinds"]["common"],"장 | 공통 GT",summary["shared_gt"],"개 | 공통 오탐 영역",summary["shared_fp_regions"],"개")
    print("HTML 보고서:",out/"index.html",flush=True)
    zip_report(out)


def self_test():
    """실제 알약 모델과 무관한 합성 객체로 정상/오분류/미탐지/위치/중복/공통 여부를 검증."""
    from types import SimpleNamespace
    from tempfile import TemporaryDirectory
    from PIL import Image
    args = SimpleNamespace(conf=.25,iou=.95,match_iou=.5)
    g = [obj(101,1,[10,10,30,30]),obj(102,1,[40,10,60,30]),obj(103,1,[70,10,90,30]),obj(104,1,[10,40,30,60])]
    a = [obj(101,.99,[10,10,30,30]),obj(102,.98,[42,10,62,30]),obj(999,.97,[70,10,90,30]),obj(101,.8,[10,10,30,30]),obj(105,.7,[70,70,90,90])]
    b = [obj(101,.99,[10,10,30,30]),obj(102,.98,[40,10,60,30]),obj(999,.96,[70,10,90,30]),obj(105,.8,[70,70,90,90])]
    da,db = diagnose(g,a,.5,.95),diagnose(g,b,.5,.95)
    assert [x["status"] for x in da["gt"]] == ["correct","localization","classification","missed"]
    assert [x["status"] for x in db["gt"]] == ["correct","correct","classification","missed"]
    assert [x["status"] for x in da["extras"]] == ["duplicate","unmatched"]
    assert iou([0,0,1,1],[1,1,2,2]) == 0 and iou([0,0,1,1],[0,0,1,1]) == 1
    nms_items = [obj(1,.8,[0,0,10,10]), obj(2,.9,[0,0,10,10]), obj(3,.7,[20,20,30,30])]
    assert apply_analysis_nms(nms_items, None) == nms_items
    assert apply_analysis_nms(nms_items, .9) == nms_items[1:]
    spec = dict(family="yolo", cfg={"post_nms_iou":.9})
    assert resolve_analysis_nms(spec, SimpleNamespace()) == (None,"baseline_off")
    assert resolve_analysis_nms(spec, SimpleNamespace(use_saved_post_nms=True)) == (.9,"saved_config")
    # 분류가 틀린 높은 점수 상자가 정답 상자를 선점하면 안 된다.
    assert diagnose([g[0]],[obj(999,.999,g[0]["xyxy"]),obj(101,.8,g[0]["xyxy"])],.5,.95)["gt"][0]["pred"] == 1
    assert diagnose([g[0]],[],.5,.95)["gt"][0]["status"] == "missed"
    assert diagnose([],a,.5,.95)["extras"][0]["status"] == "unmatched"
    r = analyze_image(dict(name="sample.png"),g,{"A":dict(predictions=a,diagnosis=da),"B":dict(predictions=b,diagnosis=db)},args)
    assert r["kind"] == "common" and len(r["common_gt"]) == 2 and len(r["common_fp"]) == 1
    assert r["common_gt"][0]["same_wrong_categories"] == {999:2}
    s = summarize([r],["A","B"])
    assert s["pairwise"][0]["same_gt"] == 2 and s["pairwise"][0]["same_wrong_category_gt"] == 1
    # 세 번째 모델을 추가하더라도 공통(2개 이상)과 전 모델 오류를 구분한다.
    clean = diagnose(g,g,.5,.95)
    three = analyze_image(dict(name="sample.png"),g,{**r["models"],"C":dict(predictions=g,diagnosis=clean)},args)
    assert len(three["common_gt"]) == 2 and not any(v["all_models_wrong"] for v in three["common_gt"])
    assert len(summarize([three],["A","B","C"])["pairwise"]) == 3
    # 모델별로 같은 사진에서 다른 GT를 틀리면 공통 오류 사진으로 오인하지 않는다.
    alt = analyze_image(dict(name="other.png"),g,{"A":dict(predictions=g[1:],diagnosis=diagnose(g,g[1:],.5,.95)),
          "B":dict(predictions=g[:1]+g[2:],diagnosis=diagnose(g,g[:1]+g[2:],.5,.95))},args)
    assert alt["kind"] == "different_objects"
    assert validate_provenance([dict(dataset_id="a",split_id="b")],dict(dataset_id="a",split_id="b"))
    try:
        validate_provenance([dict(dataset_id="wrong",split_id="b")],dict(dataset_id="a",split_id="b"),True)
    except ValueError:
        pass
    else:
        raise AssertionError("데이터 불일치 모델을 통과시킴")
    with TemporaryDirectory() as temp:
        out = Path(temp) / "report"
        out.mkdir()
        path = out/"sample.png"
        Image.new("RGB",(120,120),"#e9e7e1").save(path)
        specs = [dict(name=n,verified=True,weight=Path(n+".pt"),family="test",saved_map=None) for n in ("A","B")]
        specs[0]["maps"] = dict(map50=.999, map50_95=.9886, map75_95=.981)
        specs[1]["maps"] = dict(map50=.998, map50_95=.9921, map75_95=.987)
        s["models"] = [dict(name=spec["name"], recalculated_map=spec["maps"]) for spec in specs]
        export_tables(out,[r],s)
        report_html(out,[r],[dict(name="sample.png",path=path)],specs,s,args,dict(dataset_id="a",split_id="b"))
        assert (out/"index.html").is_file() and len(list((out/"images").rglob("*.jpg"))) == 3
        assert (out/"common_objects.csv").read_text(encoding="utf-8-sig").count("sample.png") == 2
        page = (out/"index.html").read_text(encoding="utf-8")
        assert '<th>mAP75–95</th>' in page and '<td>0.981000</td>' in page and '<td>0.987000</td>' in page
        # 과거 보고서에 해당 열이 없던 상태를 재현하여 표만 갱신한다.
        old_page = page.replace('<th>mAP75–95</th>', '').replace('<td>0.981000</td>', '').replace('<td>0.987000</td>', '')
        (out/"index.html").write_text(old_page, encoding="utf-8")
        refresh_report(out)
        refreshed = (out/"index.html").read_text(encoding="utf-8")
        assert refreshed == page
        assert len(list((out/"images").rglob("*.jpg"))) == 3
        # 이미지와 연결 파일이 모두 압축되며 다른 경로에 풀어도 HTML 링크가 유지된다.
        from zipfile import ZipFile
        archive = zip_report(out)
        original_hash = digest_file(archive)
        with ZipFile(archive) as bundle:
            assert bundle.testzip() is None
            assert "index.html" in bundle.namelist()
            assert "summary.json" in bundle.namelist()
            assert sum(n.endswith(".jpg") for n in bundle.namelist()) == 3
            assert "sample.png" not in bundle.namelist()  # 분석에 쓰이지 않는 파일은 제외
            extracted = Path(temp) / "mac_download"
            bundle.extractall(extracted)
        assert report_assets(extracted) == report_assets(out)
        assert all(digest_file(extracted / asset) == digest_file(out / asset) for asset in report_assets(out))
        # 기존 보고서에 사진이 누락된 경우 새 불완전 ZIP으로 기존 ZIP을 덮어쓰지 않는다.
        missing_image = next((out / "images").rglob("*.jpg"))
        missing_image.unlink()
        try:
            zip_report(out)
        except FileNotFoundError:
            pass
        else:
            raise AssertionError("누락 사진이 있는 보고서를 압축함")
        assert digest_file(archive) == original_hash
        # 저장값이 없는 모델은 0점이 아니라 미계산으로 표시한다.
        s["models"][0]["recalculated_map"].pop("map75_95")
        assert '<td>0.988600</td><td>미계산</td><td>0.999000</td>' in model_comparison_html(s["models"], s)
    print("자체 테스트 통과: 객체 일대일 대응, 오류 유형, 공통 오류, 3개 모델, 분할 불일치 차단, HTML/CSV/이미지 생성, ZIP 압축·이동·링크·누락 검사")


def precision_self_test():
    """정밀 오차, raw/진단 분리, 저장 캐시, 새 보고서 ZIP을 합성 자료로 테스트."""
    from tempfile import TemporaryDirectory
    from types import SimpleNamespace
    from PIL import Image
    from zipfile import ZipFile
    a=measure_geometry([10,10,50,50],[12,9,52,49])
    assert (a['x1_error_px'],a['y1_error_px'],a['center_x_error_px'],a['width_error_px'],a['max_abs_edge_px']) == (2,-1,2,0,2)
    assert a['geometry_pattern']=='translation_dominant' and a['pixel_bucket']=='(1,2]'
    b=measure_geometry([10,10,50,50],[9,8,51,52])
    assert b['center_x_error_px']==b['center_y_error_px']==0 and b['width_error_px']==2 and b['height_error_px']==4
    assert b['geometry_pattern']=='size_dominant'
    assert math.isclose(iou([0,0,40,40],[2,2,42,42]),1444/1756)
    assert distribution([])['mean'] is None and distribution([1,2,3])['p95']==2.9
    # 공식 기본 점수는 mAP75–95이며, 별도 일치성 검사는 mAP50–95를 명시해 읽는다.
    assert saved_score({"map75_95": 0.91, "map50_95": 0.99}) == 0.91
    assert saved_score({"map50_95": 0.99}) is None
    assert saved_score({"map75_95": 0.91}, "map75_95") == 0.91
    assert saved_score({"map50_95": 0.99}, "map50_95") == 0.99
    args=SimpleNamespace(conf=.25,iou=.95,match_iou=.5,pixel_tolerance=2.,zoom=6,precision_top=1)
    truth={'sample.png':[obj(101,1,[10,10,50,50]),obj(102,1,[70,70,100,100]),obj(103,1,[110,10,125,25])]}
    raw={'sample.png':[obj(101,.9,[12,10,52,50]),obj(102,.1,[70,70,100,100]),obj(999,.01,[110,10,125,25])]}
    diagnoses={name:diagnose(g,[p for p in raw[name] if p['score']>=.25],.5,.95) for name,g in truth.items()}
    with TemporaryDirectory() as td:
        root=Path(td); out=root/'report'; out.mkdir(); path=root/'sample.png'
        Image.new('RGB',(140,140),'#e9e7e1').save(path)
        rows=[dict(name='sample.png',path=path,width=140,height=140)]
        fallback=precision_objects('A',rows,truth,raw,diagnoses,None,args)
        assert len(fallback)==3 and fallback[0]['max_abs_edge_px']==2 and fallback[1]['below_diagnostic_conf'] is True
        assert fallback[1]['diagnostic_status']=='missed' and fallback[2]['pred_number'] is None and fallback[2]['max_abs_edge_px'] is None
        assert fallback[0]['coco_match95'] is None
        try:
            maps,detail=coco_evaluation(rows,truth,raw,detailed=True)
        except ImportError:
            print('정밀 자체 테스트: pycocotools 미설치 — 실제 COCO/AP/가상 채점 테스트 생략',flush=True)
            maps,detail=None,None
        oracle={}
        if detail is not None:
            assert len(detail['thresholds'])==10 and detail['thresholds'][0]['tp']==2 and detail['thresholds'][-1]['tp']==1
            assert detail['thresholds'][-1]['fn']==2 and detail['absent_category_predictions']==1
            assert math.isclose(
                sum(r['map50_95_loss_contribution'] for r in detail['classes']),
                1 - maps['map50_95']
            )
            assert math.isclose(
                sum(r['map75_95_loss_contribution'] for r in detail['classes']),
                1 - maps['map75_95']
            )
            assert team_map(rows,truth,raw,{})==maps
            empty,empty_detail=coco_evaluation(rows,truth,{'sample.png':[]},detailed=True)
            assert empty==dict(map50=0.,map50_95=0.,map75_95=0.) and empty_detail['thresholds'][0]['fn']==3
        objects=precision_objects('A',rows,truth,raw,diagnoses,detail,args)
        if detail is not None:
            assert objects[0]['coco_match95'] is False and objects[1]['coco_match95'] is True and objects[2]['coco_match95'] is False
            before=json.dumps(raw,sort_keys=True)
            oracle['A']=localization_counterfactual(rows,truth,raw,objects,{})
            assert oracle['A']['maps']['map75_95'] > maps['map75_95']
            assert json.dumps(raw,sort_keys=True) == before
        other=[{**r,'model':'B'} for r in objects]
        pair,paired=precision_pairwise({'A':objects,'B':other})
        assert len(paired)==3 and pair[0]['both_matched']==2 and pair[0]['mean_iou_delta']==0
        specs=[dict(name=n,verified=True,weight=Path(n+'.pt'),family='test',saved_map=None,maps=maps) for n in ('A','B')]
        record=analyze_image(rows[0],truth['sample.png'],{n:dict(predictions=[p for p in raw['sample.png'] if p['score']>=.25],diagnosis=diagnoses['sample.png']) for n in ('A','B')},args)
        summary=summarize([record],['A','B']); summary['models']=[dict(name=x['name'],recalculated_map=maps) for x in specs]
        for i in (1,2):
            sub=out/f'model_{i:02d}'; sub.mkdir(); save_json(sub/'predictions.json',raw)
        export_tables(out,[record],summary)
        result=build_precision_report(out,rows,{'A':objects,'B':other},{'A':detail,'B':detail},oracle,specs,args)
        assert result['summary']['gt_candidates']>=2 and result['summary']['rendered_candidates']==1
        assert len(list((out/'precision'/'zoom').glob('*.png')))==2
        report_html(out,[record],rows,specs,summary,args,dict(dataset_id='a',split_id='b'),precision=result)
        page=(out/'index.html').read_text(); assert '경계 상자 정밀 분석' in page and 'precision-query' in page
        refresh_report(out); assert (out/'index.html').read_text()==page
        archive=zip_report(out)
        with ZipFile(archive) as z:
            assert z.testzip() is None and 'precision/object_geometry.csv' in z.namelist() and 'model_01/predictions.json' in z.namelist()
        run=root/'run'; best=run/'fit'/'weights'/'best.pt'; best.parent.mkdir(parents=True); best.write_bytes(b'fake checkpoint')
        cfg=dict(model_name='yolo26n',runner='pill_yolo_team'); audit=dict(dataset_id='a',split_id='b')
        spec=dict(name='A',run=run,family='yolo',weight=best,cfg=cfg,metrics={})
        doc=dict(schema_version=1,split='val',training_provenance_verified=True,best_weights_sha256=digest_file(best),**audit)
        save_json(run/'validation_predictions.json',doc)
        cache=cached_run_spec(spec,audit); assert cache['family']=='predictions' and cache['source_weight_sha256']==digest_file(best)
        doc['best_weights_sha256']='invalid'; save_json(run/'validation_predictions.json',doc)
        try: cached_run_spec(spec,audit)
        except ValueError: pass
        else: raise AssertionError('가중치 SHA 불일치 캐시 통과')
    print('정밀 자체 테스트 통과: 소수 좌표/오차 방향/크기 변화, 낮은 conf, 미매칭, 모델 쌍, PNG 제한, HTML 갱신, ZIP, 캐시 SHA 검증',flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, ImportError, AttributeError) as error:
        print(f"오류 분석 중단 — {error}", file=sys.stderr)
        raise SystemExit(2)
