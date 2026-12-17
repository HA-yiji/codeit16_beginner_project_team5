#!/usr/bin/env python3
"""알약 객체 탐지 전용 고-IoU(mAP75–95) 3-Stage Cascade R-CNN (ResNet50-FPN-v2).

기존 팀 공유 파일(pill_faster_rcnn_team.py) 및 pill_faster_rcnn_v2.py를 수정하지 않는 독립 스크립트이며,
datasets_v4, WBF 앙상블(pill_wbf_ensemble.py), 오류 분석기(pill_error_analysis.py)와 100% 호환된다.

핵심 아키텍처 (Cai & Vasconcelos, CVPR 2018 + 알약 AP95 특화):
  1) Backbone + FPN + RPN:
     - Torchvision FasterRCNN_ResNet50_FPN_V2 사전학습 가중치 100% 계승 (Full P2[stride=4]~P5 FPN).
     - 원본 976x1280 해상도 무손실 유지 (리사이즈 없음, 32배수 패딩만 수행).
  2) 진짜 학습형 3-Stage Cascade RoIHead (CascadeRoIHeads):
     - Stage 0 (IoU>=0.50, weights=(10,10,5,5), loss×1.00): 1차 coarse 보정
     - Stage 1 (IoU>=0.65, weights=(20,20,10,10), loss×0.75): 2차 medium 보정
     - Stage 2 (IoU>=0.80, weights=(30,30,15,15), loss×0.50): 3차 AP95 초정밀 경계 보정
     - 3개 Stage의 4-Conv+FC RoIHead 모두 COCO 사전학습 가중치로 초기화 후 독립 분화 학습.
     - Cascade R-CNN 표준 Class-Agnostic 4-channel 박스 회귀기 채택 (118클래스 소규모 데이터 과적합 방지).
     - 각 Stage마다 FP32 Sharp SmoothL1(beta=1/30) + CIoU + 4변 Edge-L1 손실 + Stage별 맞춤 지터 프로포절 주입.
  3) 추론 시 Multi-Stage 분류 앙상블 + 3단계 반복 박스 보정:
     - RPN 프로포절을 Stage 0 -> Stage 1 -> Stage 2로 순차 정밀화하고,
       3개 Stage의 분류 확률을 평균(P = (P0+P1+P2)/3)해 오탐 억제와 AP95 정밀도를 동시 확보.
  4) 강건성 & 발표용 벤치마크:
     - AMP(fp16) + Gradient Accumulation + 차등 LR AdamW + Warmup + CosineAnnealingLR.
     - Model EMA + Top-3 Checkpoint Soup 자동 비교 채택 + 최종 추론 속도(ms/img, FPS) 자동 측정.

실행 예시 (Ubuntu 프로젝트 루트 ~/바탕화면/codeit_project):
  # [1] 데이터 무결성 점검
  .venv/bin/python faster-r-cnn/pill_cascade_rcnn.py --dataset-dir ./datasets_v4 --audit-only

  # [2] 3-Stage Cascade R-CNN 학습 + 검증 + WBF 호환 제출 CSV 생성
  .venv/bin/python faster-r-cnn/pill_cascade_rcnn.py \\
    --dataset-dir ./datasets_v4 \\
    --batch-size 2 --grad-accum 4 \\
    --epochs 60 --patience 15 \\
    --device cuda:0 \\
    --out ./runs_combined_v4/cascade_rcnn

  # [3] 완료된 실행의 제출 CSV 재생성
  .venv/bin/python faster-r-cnn/pill_cascade_rcnn.py \\
    --make-submission runs_combined_v4/cascade_rcnn/<실행폴더명> \\
    --device cuda:0
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import io
import json
import math
import random
import shutil
import tempfile
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

COMPETITION = "ai-16-object-detection"
MODEL_NAME = "cascade_rcnn"
ARCHITECTURE = "cascade_rcnn_resnet50_fpn_v2_3stage"
WEIGHTS_NAME = "FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT"
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff", ".mpo"}


# ── 안전한 파일 저장 및 해시 ────────────────────────────────────────────────
def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent,
            prefix=".json-", suffix=".tmp", delete=False,
        ) as file:
            temporary = Path(file.name)
            json.dump(value, file, ensure_ascii=False, indent=2, allow_nan=False)
            file.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def sha256_file(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def format_elapsed(seconds):
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def select_device(requested, torch_mod):
    if requested is None or requested == "auto":
        if torch_mod.cuda.is_available():
            return "cuda:0"
        mps = getattr(torch_mod.backends, "mps", None)
        return "mps" if mps is not None and mps.is_available() else "cpu"
    if requested == "cuda" or str(requested).isdecimal():
        requested = "cuda:" + ("0" if requested == "cuda" else str(requested))
    if requested.startswith("cuda") and not torch_mod.cuda.is_available():
        raise SystemExit("현재 Python 환경에서 CUDA를 사용할 수 없습니다.")
    if requested == "mps":
        mps = getattr(torch_mod.backends, "mps", None)
        if mps is None or not mps.is_available():
            raise SystemExit("현재 Python 환경에서 MPS를 사용할 수 없습니다.")
    return requested


# ── 데이터셋 무결성 점검 (YOLO / 팀 Faster R-CNN과 동일한 dataset_id, split_id) ─
def combined_class_names(root):
    import yaml

    cfg = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8-sig"))
    for split in ("train", "val"):
        if Path(str(cfg.get(split, "")).replace("\\", "/")) != Path("images", split):
            raise ValueError(f"data.yaml의 {split} 항목을 확인하세요. 이 묶음의 폴더는 images/{split}입니다.")
    mapping = json.loads((root / "class_map.json").read_text(encoding="utf-8-sig"))
    try:
        cfg_names = cfg["names"]
        pairs = enumerate(cfg_names) if isinstance(cfg_names, list) else cfg_names.items()
        names = {int(index): str(value) for index, value in pairs}
        original = {str(key): int(value) for key, value in mapping["original_to_yolo"].items()}
        reverse = {int(key): str(value) for key, value in mapping["yolo_to_original"].items()}
        if (
            not names
            or len(names) != len(cfg_names)
            or set(names) != set(range(len(names)))
            or len(set(names.values())) != len(names)
            or not all(v.isdecimal() for v in names.values())
            or int(cfg.get("nc", len(names))) != len(names)
            or names != reverse
            or {v: k for k, v in names.items()} != original
        ):
            raise ValueError
    except (AttributeError, TypeError, KeyError, ValueError) as error:
        raise ValueError("data.yaml의 클래스 번호와 class_map.json의 양방향 원본 약 ID가 일치하는지 확인하세요.") from error
    return names


def read_combined_split(root, split_csv=None):
    if split_csv is None:
        candidates = [p for p in (root / "dataset_split.csv", root / "dataset_split(1).csv") if p.is_file()]
        if not candidates:
            raise FileNotFoundError(f"{root}에 분할표가 없습니다. --split-csv로 경로를 지정하세요.")
        if len(candidates) == 2 and candidates[0].read_bytes() != candidates[1].read_bytes():
            raise ValueError("묶음 폴더에 서로 다른 분할표 두 개가 있습니다. --split-csv로 지정하세요.")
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
                raise ValueError(f"분할표에서 파일명이 겹칩니다: {source.name}")
            if group_split.setdefault(group, split) != split:
                raise ValueError(f"같은 group이 학습·검증에 모두 들어갑니다: {group}")
            rows[source.stem] = (split, group, source.as_posix())
    if {row[0] for row in rows.values()} != {"train", "val"}:
        raise ValueError("분할표에 학습과 검증 사진이 각각 있어야 합니다.")
    return path, rows


def combined_boxes(content, path, num_classes):
    boxes, seen, repeats = [], set(), 0
    tol = 0.00005
    for number, line in enumerate(content.decode("utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            cls, cx, cy, width, height = map(float, line.split())
            if (
                not cls.is_integer()
                or not 0 <= cls < num_classes
                or not all(math.isfinite(n) for n in (cx, cy, width, height))
                or not (0 < width <= 1 + tol and 0 < height <= 1 + tol)
                or min(cx - width / 2, cy - height / 2) < -tol
                or max(cx + width / 2, cy + height / 2) > 1 + tol
            ):
                raise ValueError
        except ValueError as error:
            raise ValueError(f"{path}:{number}: 라벨 5열 형식 오류: {line}") from error
        box = (int(cls), cx, cy, width, height)
        if box in seen:
            repeats += 1
        else:
            boxes.append(box)
            seen.add(box)
    return boxes, repeats


def inspect_bundle(root, split_csv=None):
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
            relative = image.relative_to(image_dir)
            key = image.stem
            if key not in rows:
                candidates = [stem for stem in rows if key.endswith(stem)]
                if len(candidates) != 1:
                    raise ValueError(f"분할표의 원본 파일명과 연결할 수 없습니다: {image.name}")
                key = candidates[0]
            expected, group, source = rows[key]
            if split != expected or key in matched:
                raise ValueError(f"사진이 다른 분할에 있거나 중복 연결되었습니다: {image}")
            matched.add(key)
            label = relative.with_suffix(".txt")
            if label not in labels:
                raise FileNotFoundError(f"라벨을 찾지 못했습니다: {label_dir / label}")
            labels.remove(label)
            content = image.read_bytes()
            img_hash = hashlib.sha256(content).hexdigest()
            prior = image_hashes.setdefault(img_hash, (split, image.name))
            if prior[0] != split:
                raise ValueError(f"학습·검증에 동일한 사진이 있습니다: {prior[1]} / {image.name}")
            with Image.open(io.BytesIO(content)) as opened:
                opened.load()
                img_w, img_h = opened.size
                sizes[f"{img_w}x{img_h}"] += 1
            label_bytes = (label_dir / label).read_bytes()
            boxes, repeats = combined_boxes(label_bytes, label_dir / label, len(names))
            class_counts.update(box[0] for box in boxes)
            xyxy = [
                [
                    max(0.0, cx - w / 2.0) * img_w,
                    max(0.0, cy - h / 2.0) * img_h,
                    min(1.0, cx + w / 2.0) * img_w,
                    min(1.0, cy + h / 2.0) * img_h,
                ]
                for _, cx, cy, w, h in boxes
            ]
            if any(left >= right or top >= bottom for left, top, right, bottom in xyxy):
                raise ValueError(f"면적이 0 이하인 정답 상자가 있습니다: {label_dir / label}")
            source_domain = Path(source).parts[0]
            photo_rows[split].append(dict(
                name=image.name, path=image, width=img_w, height=img_h,
                labels=[box[0] for box in boxes], boxes=xyxy, source=source_domain,
            ))
            empty += not boxes
            repeat_labels += repeats
            image_count += 1
            groups.add(group)
            sources[split][source_domain] += 1
            sample_hashes.append((source, relative.as_posix(), img_hash, hashlib.sha256(label_bytes).hexdigest()))
        if labels:
            raise ValueError(f"{label_dir}에 짝이 없는 라벨 {len(labels)}개가 있습니다.")
        splits[split] = dict(
            images=image_count, labels=image_count, empty_labels=empty,
            duplicate_label_rows=repeat_labels, objects=sum(class_counts.values()),
            classes=len(class_counts), class_objects=dict(sorted(class_counts.items())),
            groups=len(groups), sizes=dict(sorted(sizes.items())),
        )
    missing = rows.keys() - matched
    if missing:
        raise FileNotFoundError(f"분할표에만 있고 실제 폴더에는 없는 사진 {len(missing)}장")

    def digest(obj):
        return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    split_id = digest(sorted(rows.values()))
    train_ids, val_ids = set(splits["train"]["class_objects"]), set(splits["val"]["class_objects"])
    audit = dict(
        dataset_root=str(root), yaml_path=str(root / "data.yaml"),
        class_map_path=str(root / "class_map.json"), split_csv_path=str(split_csv),
        split_id=split_id, dataset_id=digest([split_id, names, sorted(sample_hashes)]),
        num_classes=len(names), splits=splits,
        source_counts={k: dict(v) for k, v in sources.items()},
        class_ids_train_only=sorted(train_ids - val_ids),
        class_ids_val_only=sorted(val_ids - train_ids),
    )
    return names, audit, photo_rows


def find_test_rows(test_dir=None, reference_root=None):
    from PIL import Image

    if test_dir is not None:
        base = Path(test_dir).expanduser().resolve()
        candidates = (base / "test_images", base / "sprint_ai_project1_data" / "test_images", base)
    else:
        bases = [Path.cwd(), Path(__file__).resolve().parent, Path(__file__).resolve().parent.parent]
        if reference_root is not None:
            bases.extend(Path(reference_root).resolve().parents[:3])
        candidates = []
        for base in bases:
            candidates.extend((
                base / "test_images",
                base / "sprint_ai_project1_data" / "test_images",
                base / COMPETITION / "sprint_ai_project1_data" / "test_images",
            ))
        candidates.append(
            Path.home() / ".cache" / "kagglehub" / "competitions" / COMPETITION / "sprint_ai_project1_data" / "test_images"
        )

    seen = set()
    for folder in candidates:
        folder = folder.resolve()
        if folder in seen or not folder.is_dir():
            continue
        seen.add(folder)
        pngs = sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() == ".png")
        if len(pngs) != 842:
            continue
        rows = []
        for photo in pngs:
            if not (photo.stem.isascii() and photo.stem.isdecimal()):
                raise ValueError(f"테스트 사진 파일명은 숫자 image_id여야 합니다: {photo.name}")
            with Image.open(photo) as img:
                w, h = img.size
            rows.append(dict(name=photo.name, path=photo, image_id=int(photo.stem), width=w, height=h, boxes=[], labels=[]))
        rows.sort(key=lambda r: r["image_id"])
        if len({r["image_id"] for r in rows}) != 842:
            raise ValueError("중복된 테스트 image_id가 있습니다.")
        return folder, rows
    raise FileNotFoundError("대회 test_images(842장) 폴더를 찾지 못했습니다. --test-dir로 직접 지정하세요.")


# ── 알약 물리 법칙 준수 증강 (No HFlip / No Unsharp / GT 잘림 방지) ──────────
class PillSafeAugment:
    def __init__(self, *, scale=0.05, translate=0.02, brightness=0.15, contrast=0.12, saturation=0.15, hue=0.005, prob=0.8):
        self.scale = float(scale)
        self.translate = float(translate)
        self.brightness = float(brightness)
        self.contrast = float(contrast)
        self.saturation = float(saturation)
        self.hue = float(hue)
        self.prob = float(prob)

    def _apply_safe_affine(self, image_t, boxes_t):
        import torch
        import torch.nn.functional as F

        if (self.scale <= 0.0 and self.translate <= 0.0) or random.random() > self.prob:
            return image_t, boxes_t

        _, h, w = image_t.shape
        cx, cy = w * 0.5, h * 0.5
        margin = 2.0

        for _ in range(6):
            s = random.uniform(1.0 - self.scale, 1.0 + self.scale) if self.scale > 0 else 1.0
            dx = random.uniform(-self.translate * w, self.translate * w) if self.translate > 0 else 0.0
            dy = random.uniform(-self.translate * h, self.translate * h) if self.translate > 0 else 0.0
            if boxes_t.numel() > 0:
                nx1 = (boxes_t[:, 0] - cx) * s + cx + dx
                ny1 = (boxes_t[:, 1] - cy) * s + cy + dy
                nx2 = (boxes_t[:, 2] - cx) * s + cx + dx
                ny2 = (boxes_t[:, 3] - cy) * s + cy + dy
                if (
                    float(nx1.min()) < margin
                    or float(ny1.min()) < margin
                    or float(nx2.max()) > w - margin
                    or float(ny2.max()) > h - margin
                ):
                    continue
                new_boxes = torch.stack([nx1, ny1, nx2, ny2], dim=1)
            else:
                new_boxes = boxes_t

            inv_s = 1.0 / s
            tx = -2.0 * dx / (w * s)
            ty = -2.0 * dy / (h * s)
            theta = torch.tensor([[[inv_s, 0.0, tx], [0.0, inv_s, ty]]], dtype=image_t.dtype)
            grid = F.affine_grid(theta, size=(1, 3, h, w), align_corners=False)
            warped = F.grid_sample(
                image_t.unsqueeze(0), grid,
                mode="bilinear", padding_mode="border", align_corners=False,
            ).squeeze(0)
            return warped.clamp(0.0, 1.0), new_boxes

        return image_t, boxes_t

    def _apply_photometric(self, image_t):
        from torchvision.transforms import functional as TF

        if random.random() > self.prob:
            return image_t
        img = image_t
        if self.brightness > 0:
            img = TF.adjust_brightness(img, random.uniform(1.0 - self.brightness, 1.0 + self.brightness))
        if self.contrast > 0:
            img = TF.adjust_contrast(img, random.uniform(1.0 - self.contrast, 1.0 + self.contrast))
        if self.saturation > 0:
            img = TF.adjust_saturation(img, random.uniform(1.0 - self.saturation, 1.0 + self.saturation))
        if self.hue > 0:
            img = TF.adjust_hue(img, random.uniform(-self.hue, self.hue))
        return img.clamp(0.0, 1.0)

    def __call__(self, image_t, boxes_t):
        image_t, boxes_t = self._apply_safe_affine(image_t, boxes_t)
        image_t = self._apply_photometric(image_t)
        return image_t, boxes_t


class PillDataset:
    def __init__(self, rows, *, augment=None):
        self.rows = rows
        self.augment = augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        import torch
        from PIL import Image
        from torchvision.transforms.functional import to_tensor

        row = self.rows[index]
        with Image.open(row["path"]) as photo:
            image = to_tensor(photo.convert("RGB"))
        boxes = torch.tensor(row["boxes"], dtype=torch.float32).reshape(-1, 4)
        labels = torch.tensor([cid + 1 for cid in row["labels"]], dtype=torch.int64)
        if self.augment is not None and boxes.numel() > 0:
            image, boxes = self.augment(image, boxes)
        return image, {"boxes": boxes, "labels": labels}, row["name"]


def detection_batch(samples):
    return tuple(zip(*samples))


# ── 3-Stage Cascade R-CNN 핵심 모듈 ─────────────────────────────────────────
def _sanitize_xyxy(boxes, *, min_size=1.0):
    import torch

    b = boxes.float()
    x1 = b[:, 0]
    y1 = b[:, 1]
    x2 = torch.maximum(b[:, 2], x1 + min_size)
    y2 = torch.maximum(b[:, 3], y1 + min_size)
    return torch.stack([x1, y1, x2, y2], dim=1)


def _generate_stage_jitter_proposals(gt_boxes, image_shape, *, num_per_gt=12, low_scale=0.025, high_scale=0.065):
    """각 Cascade Stage의 IoU 임계값에 맞춘 현실적인 경계 오차 프로포절을 생성해 주입한다."""
    import torch

    if num_per_gt <= 0 or gt_boxes.numel() == 0:
        return gt_boxes.new_zeros((0, 4))

    h, w = float(image_shape[0]), float(image_shape[1])
    n = gt_boxes.shape[0]
    base = gt_boxes.unsqueeze(1).expand(n, num_per_gt, 4).reshape(-1, 4).float()
    bw = (base[:, 2] - base[:, 0]).clamp(min=4.0)
    bh = (base[:, 3] - base[:, 1]).clamp(min=4.0)

    half = (n * num_per_gt) // 2
    scales = torch.empty((n * num_per_gt, 1), device=base.device, dtype=torch.float32)
    scales[:half] = float(low_scale)
    scales[half:] = float(high_scale)

    noise = (torch.rand((n * num_per_gt, 4), device=base.device, dtype=torch.float32) * 2.0 - 1.0) * scales
    x1 = (base[:, 0] + noise[:, 0] * bw).clamp(0.0, w - 2.0)
    y1 = (base[:, 1] + noise[:, 1] * bh).clamp(0.0, h - 2.0)
    x2 = (base[:, 2] + noise[:, 2] * bw).clamp(2.0, w)
    y2 = (base[:, 3] + noise[:, 3] * bh).clamp(2.0, h)

    valid = (x2 - x1 >= 4.0) & (y2 - y1 >= 4.0)
    out = torch.stack([x1, y1, x2, y2], dim=1)[valid]
    return out.to(dtype=gt_boxes.dtype)


def _make_cascade_roi_heads(
    base_roi_heads,
    num_classes_with_bg,
    *,
    stage_ious=(0.50, 0.65, 0.80),
    stage_loss_weights=(1.0, 0.75, 0.50),
    stage_reg_weights=((10.0, 10.0, 5.0, 5.0), (20.0, 20.0, 10.0, 10.0), (30.0, 30.0, 15.0, 15.0)),
    box_l1_beta=1.0 / 30.0,
    box_l1_weight=2.0,
    box_ciou_weight=2.5,
    box_edge_weight=1.0,
    jitter_per_gt=12,
    score_thresh=0.001,
    nms_thresh=0.50,
    detections_per_img=100,
    batch_size_per_image=512,
    positive_fraction=0.35,
):
    """Torchvision RoIHeads를 3-Stage Cascade RoIHeads(Class-Agnostic Box Regression + Multi-Stage Cls Ensemble)로 교체한다."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torchvision.models.detection import _utils as det_utils
    from torchvision.ops import boxes as box_ops
    from torchvision.ops import complete_box_iou_loss

    class CascadeBoxPredictor(nn.Module):
        """Cascade R-CNN 표준 예측기: 분류는 (C+1)클래스, 박스 회귀는 Class-Agnostic 4채널."""

        def __init__(self, in_channels, num_classes):
            super().__init__()
            self.cls_score = nn.Linear(in_channels, num_classes)
            self.bbox_pred = nn.Linear(in_channels, 4)
            nn.init.normal_(self.cls_score.weight, std=0.01)
            nn.init.constant_(self.cls_score.bias, 0.0)
            nn.init.normal_(self.bbox_pred.weight, std=0.001)
            nn.init.constant_(self.bbox_pred.bias, 0.0)

        def forward(self, x):
            if x.dim() == 4:
                x = torch.flatten(x, start_dim=1)
            return self.cls_score(x), self.bbox_pred(x)

    class CascadeRoIHeads(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_stages = len(stage_ious)
            self.stage_ious = tuple(float(v) for v in stage_ious)
            self.stage_loss_weights = tuple(float(v) for v in stage_loss_weights)
            self.box_roi_pool = base_roi_heads.box_roi_pool

            in_features = base_roi_heads.box_predictor.cls_score.in_features
            # 3개 Stage 모두 사전학습된 4-Conv+FC box_head 가중치로 초기화 후 독립 분화 학습
            self.box_heads = nn.ModuleList([copy.deepcopy(base_roi_heads.box_head) for _ in range(self.num_stages)])
            self.box_predictors = nn.ModuleList([
                CascadeBoxPredictor(in_features, num_classes_with_bg) for _ in range(self.num_stages)
            ])

            self.matchers = [
                det_utils.Matcher(iou_t, iou_t, allow_low_quality_matches=False)
                for iou_t in self.stage_ious
            ]
            self.samplers = [
                det_utils.BalancedPositiveNegativeSampler(int(batch_size_per_image), float(positive_fraction))
                for _ in range(self.num_stages)
            ]
            self.box_coders = [
                det_utils.BoxCoder(weights=tuple(float(w) for w in reg_w))
                for reg_w in stage_reg_weights
            ]

            self.box_l1_beta = float(box_l1_beta)
            self.box_l1_weight = float(box_l1_weight)
            self.box_ciou_weight = float(box_ciou_weight)
            self.box_edge_weight = float(box_edge_weight)
            self.jitter_per_gt = int(jitter_per_gt)
            self.score_thresh = float(score_thresh)
            self.nms_thresh = float(nms_thresh)
            self.detections_per_img = int(detections_per_img)
            # Stage별 지터 반경 (Stage가 올라갈수록 더 좁은 고-IoU 구간 집중)
            self.stage_jitter_scales = (
                (0.035, 0.090),
                (0.020, 0.055),
                (0.010, 0.030),
            )

        def _assign_targets(self, stage_idx, proposals, targets):
            matcher = self.matchers[stage_idx]
            matched_idxs_list = []
            labels_list = []
            for props_in_img, tgt in zip(proposals, targets, strict=True):
                gt_boxes = tgt["boxes"]
                gt_labels = tgt["labels"]
                if gt_boxes.numel() == 0:
                    device = props_in_img.device
                    clamped_matched = torch.zeros((props_in_img.shape[0],), dtype=torch.int64, device=device)
                    labels_in_img = torch.zeros((props_in_img.shape[0],), dtype=torch.int64, device=device)
                else:
                    match_quality = box_ops.box_iou(gt_boxes.float(), props_in_img.float())
                    matched_idxs = matcher(match_quality)
                    clamped_matched = matched_idxs.clamp(min=0)
                    labels_in_img = gt_labels[clamped_matched].to(dtype=torch.int64)
                    bg_inds = matched_idxs == matcher.BELOW_LOW_THRESHOLD
                    labels_in_img[bg_inds] = 0
                    ignore_inds = matched_idxs == matcher.BETWEEN_THRESHOLDS
                    labels_in_img[ignore_inds] = -1
                matched_idxs_list.append(clamped_matched)
                labels_list.append(labels_in_img)
            return matched_idxs_list, labels_list

        def _select_stage_samples(self, stage_idx, proposals, targets, image_shapes):
            # GT + Stage 맞춤 지터 프로포절 주입
            low_s, high_s = self.stage_jitter_scales[min(stage_idx, len(self.stage_jitter_scales) - 1)]
            aug_proposals = []
            for props, tgt, shape in zip(proposals, targets, image_shapes, strict=True):
                parts = [props, tgt["boxes"].to(dtype=props.dtype)]
                if self.jitter_per_gt > 0 and tgt["boxes"].numel() > 0:
                    jit = _generate_stage_jitter_proposals(
                        tgt["boxes"], shape,
                        num_per_gt=self.jitter_per_gt,
                        low_scale=low_s, high_scale=high_s,
                    ).to(dtype=props.dtype)
                    if jit.numel() > 0:
                        parts.append(jit)
                aug_proposals.append(torch.cat(parts, dim=0))

            matched_idxs, labels = self._assign_targets(stage_idx, aug_proposals, targets)
            pos_masks, neg_masks = self.samplers[stage_idx](labels)

            sampled_props, sampled_matched, sampled_labels, sampled_gt_boxes = [], [], [], []
            for p_img, m_img, l_img, pos_m, neg_m, tgt in zip(
                aug_proposals, matched_idxs, labels, pos_masks, neg_masks, targets, strict=True
            ):
                keep = torch.where(pos_m | neg_m)[0]
                sampled_props.append(p_img[keep])
                sampled_matched.append(m_img[keep])
                sampled_labels.append(l_img[keep])
                if tgt["boxes"].numel() > 0:
                    sampled_gt_boxes.append(tgt["boxes"][m_img[keep]])
                else:
                    sampled_gt_boxes.append(p_img.new_zeros((keep.numel(), 4)))

            reg_targets = self.box_coders[stage_idx].encode(
                [b.float() for b in sampled_gt_boxes],
                [p.float() for p in sampled_props],
            )
            return sampled_props, sampled_labels, sampled_gt_boxes, reg_targets

        def _refine_boxes_for_next_stage(self, stage_idx, proposals, box_deltas, image_shapes):
            """현재 Stage가 예측한 class-agnostic delta로 박스를 보정해 다음 Stage 입력으로 넘긴다."""
            boxes_per_img = [p.shape[0] for p in proposals]
            deltas_split = box_deltas.detach().float().split(boxes_per_img, dim=0)
            coder = self.box_coders[stage_idx]
            next_proposals = []
            for props_i, deltas_i, shape_i in zip(proposals, deltas_split, image_shapes, strict=True):
                if props_i.numel() == 0:
                    next_proposals.append(props_i)
                    continue
                decoded = coder.decode_single(deltas_i, props_i.float()).reshape(-1, 4)
                clipped = box_ops.clip_boxes_to_image(decoded, shape_i)
                # 폭/높이가 너무 찌그러지지 않도록 최소 2px 보장
                clipped = _sanitize_xyxy(clipped, min_size=2.0)
                clipped = box_ops.clip_boxes_to_image(clipped, shape_i)
                next_proposals.append(clipped.to(dtype=props_i.dtype))
            return next_proposals

        def _compute_stage_loss(self, stage_idx, class_logits, box_deltas, sampled_props, sampled_labels, sampled_gt_boxes, reg_targets):
            labels_cat = torch.cat(sampled_labels, dim=0)
            cls_loss = F.cross_entropy(class_logits.float(), labels_cat)

            pos_inds = torch.where(labels_cat > 0)[0]
            if pos_inds.numel() > 0:
                pred_deltas = box_deltas.float()[pos_inds]
                tgt_deltas = torch.cat(reg_targets, dim=0).float()[pos_inds]
                pos_props = torch.cat(sampled_props, dim=0).float()[pos_inds]
                pos_gts = torch.cat(sampled_gt_boxes, dim=0).float()[pos_inds]

                # (A) Sharp SmoothL1 on encoded deltas
                l1_per_box = F.smooth_l1_loss(
                    pred_deltas, tgt_deltas, beta=self.box_l1_beta, reduction="none"
                ).sum(dim=1)
                loss_l1 = l1_per_box.sum() / max(1, labels_cat.numel())

                # (B) Pixel-space CIoU Loss (FP32 안전 클램핑)
                decoded = self.box_coders[stage_idx].decode_single(pred_deltas, pos_props).reshape(-1, 4)
                pred_xyxy = _sanitize_xyxy(decoded, min_size=1.0)
                gt_xyxy = _sanitize_xyxy(pos_gts, min_size=1.0)
                ciou_per_box = complete_box_iou_loss(pred_xyxy, gt_xyxy, reduction="none")
                ciou_per_box = torch.nan_to_num(ciou_per_box, nan=0.0, posinf=2.0, neginf=0.0).clamp(0.0, 2.0)
                loss_ciou = ciou_per_box.mean()

                # (C) Normalized 4-Edge L1 Loss
                gt_w = (gt_xyxy[:, 2] - gt_xyxy[:, 0]).clamp(min=4.0)
                gt_h = (gt_xyxy[:, 3] - gt_xyxy[:, 1]).clamp(min=4.0)
                edge_err = (
                    (pred_xyxy[:, 0] - gt_xyxy[:, 0]).abs() / gt_w
                    + (pred_xyxy[:, 2] - gt_xyxy[:, 2]).abs() / gt_w
                    + (pred_xyxy[:, 1] - gt_xyxy[:, 1]).abs() / gt_h
                    + (pred_xyxy[:, 3] - gt_xyxy[:, 3]).abs() / gt_h
                )
                loss_edge = edge_err.mean()

                box_loss = (
                    self.box_l1_weight * loss_l1
                    + self.box_ciou_weight * loss_ciou
                    + self.box_edge_weight * loss_edge
                )
            else:
                box_loss = box_deltas.float().sum() * 0.0

            w = self.stage_loss_weights[stage_idx]
            return w * cls_loss, w * box_loss

        def _postprocess(self, probs_per_img, boxes_per_img, image_shapes):
            all_boxes, all_scores, all_labels = [], [], []
            num_classes = probs_per_img[0].shape[-1] if probs_per_img else num_classes_with_bg
            for probs, boxes, shape in zip(probs_per_img, boxes_per_img, image_shapes, strict=True):
                if boxes.numel() == 0:
                    device = boxes.device
                    all_boxes.append(boxes.new_zeros((0, 4)))
                    all_scores.append(probs.new_zeros((0,)))
                    all_labels.append(torch.zeros((0,), dtype=torch.int64, device=device))
                    continue

                device = probs.device
                n_props = boxes.shape[0]
                boxes = box_ops.clip_boxes_to_image(boxes.float(), shape)

                # 배경(0) 제외하고 클래스 1..C에 대해 (n_props, C) 확장
                fg_scores = probs[:, 1:]  # [N, C]
                labels = torch.arange(1, num_classes, device=device).view(1, -1).expand(n_props, -1)
                expanded_boxes = boxes.unsqueeze(1).expand(n_props, num_classes - 1, 4)

                flat_boxes = expanded_boxes.reshape(-1, 4)
                flat_scores = fg_scores.reshape(-1)
                flat_labels = labels.reshape(-1)

                keep = torch.where(flat_scores > self.score_thresh)[0]
                flat_boxes, flat_scores, flat_labels = flat_boxes[keep], flat_scores[keep], flat_labels[keep]

                keep = box_ops.remove_small_boxes(flat_boxes, min_size=1e-2)
                flat_boxes, flat_scores, flat_labels = flat_boxes[keep], flat_scores[keep], flat_labels[keep]

                keep = box_ops.batched_nms(flat_boxes, flat_scores, flat_labels, self.nms_thresh)
                keep = keep[:self.detections_per_img]
                all_boxes.append(flat_boxes[keep])
                all_scores.append(flat_scores[keep])
                all_labels.append(flat_labels[keep])
            return all_boxes, all_scores, all_labels

        def forward(self, features, proposals, image_shapes, targets=None):
            if self.training:
                if targets is None:
                    raise ValueError("학습 모드에서는 targets가 필요합니다.")
                losses = {}
                cur_proposals = proposals
                for s in range(self.num_stages):
                    sampled_props, sampled_labels, sampled_gt_boxes, reg_targets = self._select_stage_samples(
                        s, cur_proposals, targets, image_shapes
                    )
                    roi_feats = self.box_roi_pool(features, sampled_props, image_shapes)
                    roi_feats = self.box_heads[s](roi_feats)
                    cls_logits, box_deltas = self.box_predictors[s](roi_feats)

                    cls_loss, box_loss = self._compute_stage_loss(
                        s, cls_logits, box_deltas, sampled_props, sampled_labels, sampled_gt_boxes, reg_targets
                    )
                    losses[f"loss_s{s}_cls"] = cls_loss
                    losses[f"loss_s{s}_box"] = box_loss

                    if s < self.num_stages - 1:
                        # 다음 Stage 입력: 현재 Stage의 보정된 박스(양성/음성 모두 포함, detach로 gradient 분리)
                        cur_proposals = self._refine_boxes_for_next_stage(s, sampled_props, box_deltas, image_shapes)

                return [], losses

            # ── 추론: 3단계 순차 박스 정밀화 + 3개 Stage 분류 확률 앙상블 ──
            cur_proposals = proposals
            boxes_per_img = [p.shape[0] for p in cur_proposals]
            sum_probs = None
            for s in range(self.num_stages):
                roi_feats = self.box_roi_pool(features, cur_proposals, image_shapes)
                roi_feats = self.box_heads[s](roi_feats)
                cls_logits, box_deltas = self.box_predictors[s](roi_feats)
                probs = F.softmax(cls_logits.float(), dim=-1)
                sum_probs = probs if sum_probs is None else (sum_probs + probs)
                cur_proposals = self._refine_boxes_for_next_stage(s, cur_proposals, box_deltas, image_shapes)

            avg_probs = sum_probs / float(self.num_stages)
            probs_split = list(avg_probs.split(boxes_per_img, dim=0))
            boxes_out, scores_out, labels_out = self._postprocess(probs_split, cur_proposals, image_shapes)
            results = [
                {"boxes": b, "labels": l, "scores": sc}
                for b, sc, l in zip(boxes_out, scores_out, labels_out, strict=True)
            ]
            return results, {}

    return CascadeRoIHeads()


def keep_original_size(transform):
    from torchvision.models.detection.transform import GeneralizedRCNNTransform

    class OriginalSizeTransform(GeneralizedRCNNTransform):
        def resize(self, image, target=None):
            return image, target

    return OriginalSizeTransform(
        transform.min_size, transform.max_size,
        transform.image_mean, transform.image_std,
        size_divisible=transform.size_divisible,
    )


def _restore_frozen_bn(module):
    import torch
    from torchvision.ops.misc import FrozenBatchNorm2d

    for name, child in list(module.named_children()):
        if isinstance(child, torch.nn.BatchNorm2d):
            setattr(module, name, FrozenBatchNorm2d(child.num_features, eps=1e-5))
        else:
            _restore_frozen_bn(child)


def build_cascade_rcnn(
    num_classes,
    *,
    pretrained=True,
    trainable_backbone_layers=3,
    conf_threshold=0.001,
    nms_threshold=0.50,
    max_detections=100,
    cascade_args=None,
):
    from torchvision.models.detection import (
        FasterRCNN_ResNet50_FPN_V2_Weights,
        fasterrcnn_resnet50_fpn_v2,
    )

    weights = FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None
    model = fasterrcnn_resnet50_fpn_v2(
        weights=weights,
        weights_backbone=None,
        trainable_backbone_layers=int(trainable_backbone_layers),
        box_score_thresh=float(conf_threshold),
        box_detections_per_img=int(max_detections),
    )
    if not pretrained:
        _restore_frozen_bn(model.backbone.body)
    model.transform = keep_original_size(model.transform)

    cargs = cascade_args or {}
    model.roi_heads = _make_cascade_roi_heads(
        model.roi_heads,
        int(num_classes) + 1,
        stage_ious=cargs.get("stage_ious", (0.50, 0.65, 0.80)),
        stage_loss_weights=cargs.get("stage_loss_weights", (1.0, 0.75, 0.50)),
        box_l1_beta=cargs.get("box_l1_beta", 1.0 / 30.0),
        box_l1_weight=cargs.get("box_l1_weight", 2.0),
        box_ciou_weight=cargs.get("box_ciou_weight", 2.5),
        box_edge_weight=cargs.get("box_edge_weight", 1.0),
        jitter_per_gt=cargs.get("jitter_per_gt", 12),
        score_thresh=float(conf_threshold),
        nms_thresh=float(nms_threshold),
        detections_per_img=int(max_detections),
    )
    return model


# ── 강건성: Model EMA & Top-K Checkpoint Soup ───────────────────────────────
class ModelEMA:
    def __init__(self, model, decay=0.996, tau=250.0):
        self.decay = float(decay)
        self.tau = float(tau)
        self.updates = 0
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    def update(self, model):
        import torch

        self.updates += 1
        d = self.decay * (1.0 - math.exp(-self.updates / self.tau))
        with torch.no_grad():
            msd = model.state_dict()
            for k, v in self.ema.state_dict().items():
                src = msd[k].detach()
                if v.dtype.is_floating_point:
                    v.mul_(d).add_(src.to(dtype=v.dtype), alpha=1.0 - d)
                else:
                    v.copy_(src)


def average_state_dicts(checkpoint_paths):
    import torch

    if not checkpoint_paths:
        raise ValueError("평균낼 체크포인트가 없습니다.")
    states = [torch.load(p, map_location="cpu", weights_only=True) for p in checkpoint_paths]
    if len(states) == 1:
        return states[0]

    averaged = {}
    keys = list(states[0].keys())
    inv_k = 1.0 / len(states)
    for k in keys:
        t0 = states[0][k]
        if t0.dtype.is_floating_point:
            acc = t0.float().clone()
            for s in states[1:]:
                acc.add_(s[k].float())
            acc.mul_(inv_k)
            averaged[k] = acc.to(dtype=t0.dtype)
        else:
            averaged[k] = t0.clone()
    return averaged


# ── 추론, 속도 벤치마크 & 공식 COCO 채점기 ───────────────────────────────────
def box_iou_xyxy(a, b):
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def xywh(box):
    x1, y1, x2, y2 = box
    return [x1, y1, x2 - x1, y2 - y1]


def predict_dataset(model, loader, device, *, use_amp=False):
    import torch

    model.eval()
    predictions = {}
    amp_enabled = bool(use_amp and str(device).startswith("cuda"))
    with torch.inference_mode():
        for images, _, names in loader:
            gpu_imgs = [img.to(device, non_blocking=True) for img in images]
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                outputs = model(gpu_imgs)
            for name, out in zip(names, outputs, strict=True):
                boxes = out["boxes"].float().cpu().tolist()
                labels = out["labels"].cpu().tolist()
                scores = out["scores"].float().cpu().tolist()
                items = []
                for lbl, sc, box in zip(labels, scores, boxes, strict=True):
                    x1, y1, x2, y2 = box
                    if lbl >= 1 and 0.0 < sc <= 1.0 and x1 < x2 and y1 < y2:
                        items.append((int(lbl) - 1, float(sc), [float(x1), float(y1), float(x2), float(y2)]))
                items.sort(key=lambda x: -x[1])
                predictions[name] = items
    return predictions


def benchmark_inference_speed(model, val_rows, device, *, use_amp=False, warmup=10, num_images=50):
    """발표용 동일 환경(batch=1) 추론 지연시간(ms/img)과 FPS를 측정한다."""
    from time import perf_counter
    import torch
    from PIL import Image
    from torchvision.transforms.functional import to_tensor

    model.eval()
    amp_enabled = bool(use_amp and str(device).startswith("cuda"))
    sample_rows = val_rows[:min(len(val_rows), max(1, num_images))]
    tensors = []
    for r in sample_rows:
        with Image.open(r["path"]) as img:
            tensors.append(to_tensor(img.convert("RGB")).to(device))

    with torch.inference_mode():
        for i in range(min(warmup, len(tensors))):
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                _ = model([tensors[i]])
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
        t0 = perf_counter()
        for t in tensors:
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                _ = model([t])
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
        elapsed = perf_counter() - t0

    ms_per_img = (elapsed / len(tensors)) * 1000.0
    fps = len(tensors) / max(elapsed, 1e-9)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return dict(
        measured_images=len(tensors),
        batch_size=1,
        amp=amp_enabled,
        latency_ms_per_img=round(ms_per_img, 3),
        fps=round(fps, 3),
        total_params_m=round(total_params / 1e6, 3),
        trainable_params_m=round(trainable_params / 1e6, 3),
    )


def evaluate_predictions(val_rows, predictions, num_classes):
    import numpy as np

    below95 = 0
    ious = []
    for row in val_rows:
        preds = predictions[row["name"]][:100]
        for cid, gt_box in zip(row["labels"], row["boxes"], strict=True):
            best_sc = -1.0
            best_iou = 0.0
            for p_cid, p_sc, p_box in preds:
                if p_cid == cid:
                    iou = box_iou_xyxy(gt_box, p_box)
                    if iou >= 0.5 and p_sc > best_sc:
                        best_sc = p_sc
                        best_iou = iou
            if best_sc < 0.0:
                below95 += 1
            else:
                ious.append(best_iou)
                if best_iou < 0.95:
                    below95 += 1
    mean_iou = sum(ious) / len(ious) if ious else 0.0

    image_ids = {name: i for i, name in enumerate(sorted(r["name"] for r in val_rows), 1)}
    class_ids = sorted({cid for r in val_rows for cid in r["labels"]})
    truth, detected = [], []
    for row in val_rows:
        img_id = image_ids[row["name"]]
        for cid, box in zip(row["labels"], row["boxes"], strict=True):
            b = xywh(box)
            truth.append(dict(id=len(truth) + 1, image_id=img_id, category_id=cid, bbox=b, area=b[2] * b[3], iscrowd=0))
        for cid, sc, box in predictions[row["name"]]:
            if 0 <= cid < num_classes and 0 < sc <= 1.0:
                x1 = min(max(0.0, box[0]), float(row["width"]))
                y1 = min(max(0.0, box[1]), float(row["height"]))
                x2 = min(max(0.0, box[2]), float(row["width"]))
                y2 = min(max(0.0, box[3]), float(row["height"]))
                if x1 < x2 and y1 < y2:
                    detected.append(dict(image_id=img_id, category_id=cid, bbox=xywh([x1, y1, x2, y2]), score=sc))

    if not detected:
        return dict(
            map50=0.0, map50_95=0.0, map75_95=0.0, ap95=0.0,
            below95=below95, mean_iou=mean_iou, precision=0.0, recall=0.0,
        )

    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with redirect_stdout(io.StringIO()):
        gt = COCO()
        gt.dataset = dict(
            info={},
            images=[dict(id=i) for i in image_ids.values()],
            categories=[dict(id=c, name=str(c)) for c in class_ids],
            annotations=truth,
        )
        gt.createIndex()
        scorer = COCOeval(gt, gt.loadRes(detected), "bbox")
        scorer.evaluate()
        scorer.accumulate()

    prec_arr = scorer.eval["precision"][:, :, :, 0, -1]

    def avg(arr):
        valid = arr[arr >= 0]
        return float(valid.mean()) if valid.size else 0.0

    area_all = scorer.params.areaRng[scorer.params.areaRngLbl.index("all")]
    iou_idx = list(scorer.params.iouThrs).index(0.5)
    by_class = defaultdict(list)
    for img_eval in scorer.evalImgs:
        if img_eval is not None and img_eval["aRng"] == area_all:
            by_class[img_eval["category_id"]].append(img_eval)
    per_class = []
    for imgs in by_class.values():
        gt_cnt = sum(np.count_nonzero(im["gtIgnore"] == 0) for im in imgs)
        if gt_cnt == 0:
            continue
        scs = np.concatenate([im["dtScores"] for im in imgs])
        mtc = np.concatenate([im["dtMatches"][iou_idx] > 0 for im in imgs])
        inc = np.concatenate([im["dtIgnore"][iou_idx] == 0 for im in imgs])
        scs, mtc = scs[inc], mtc[inc]
        order = np.argsort(-scs, kind="stable")
        per_class.append((scs[order], mtc[order], gt_cnt))
    precision_val = recall_val = 0.0
    if any(s.size for s, _, _ in per_class):
        thrs = np.unique(np.concatenate([s for s, _, _ in per_class]))[::-1]
        pr_a, rc_a, f1_a = np.zeros((3, len(thrs)))
        for scs, mtc, gt_cnt in per_class:
            kept = np.searchsorted(-scs, -thrs, side="right")
            corr = np.r_[0, mtc.cumsum()][kept]
            pr_a += corr / np.maximum(kept, 1)
            rc_a += corr / gt_cnt
            f1_a += 2 * corr / (kept + gt_cnt)
        pr_a /= len(per_class)
        rc_a /= len(per_class)
        f1_a /= len(per_class)
        best_i = int(np.flatnonzero(np.isclose(f1_a, f1_a.max(), rtol=1e-12, atol=1e-14))[0])
        precision_val, recall_val = float(pr_a[best_i]), float(rc_a[best_i])

    return dict(
        map50=avg(prec_arr[0]),
        map50_95=avg(prec_arr),
        map75_95=avg(prec_arr[5:]),
        ap95=avg(prec_arr[9]),
        below95=below95,
        mean_iou=mean_iou,
        precision=precision_val,
        recall=recall_val,
    )


def score_rank_key(sc):
    return (
        round(sc["map75_95"], 8),
        round(sc["ap95"], 8),
        -sc["below95"],
        round(sc["mean_iou"], 8),
        round(sc["map50_95"], 8),
    )


def evaluate_by_source(val_rows, predictions, num_classes):
    by_src = defaultdict(list)
    for row in val_rows:
        by_src[row.get("source", "unknown")].append(row)
    summary = {}
    for src, rows in sorted(by_src.items()):
        sc = evaluate_predictions(rows, predictions, num_classes)
        summary[src] = dict(
            images=len(rows),
            objects=sum(len(r["labels"]) for r in rows),
            map75_95=sc["map75_95"],
            ap95=sc["ap95"],
            below95=sc["below95"],
            mean_iou=sc["mean_iou"],
        )
    return summary


# ── 저장: validation_predictions.json & submission.csv (WBF 100% 호환) ───────
def save_wbf_compatible_val_preds(work, predictions, val_rows, names, audit, config, best_path, device):
    weight_hash = sha256_file(best_path)
    formatted = {}
    for row in val_rows:
        w, h = float(row["width"]), float(row["height"])
        items = []
        for cid, sc, box in predictions[row["name"]]:
            x1 = min(max(0.0, box[0]), w)
            y1 = min(max(0.0, box[1]), h)
            x2 = min(max(0.0, box[2]), w)
            y2 = min(max(0.0, box[3]), h)
            if 0.0 < sc <= 1.0 and 0.0 <= x1 < x2 <= w and 0.0 <= y1 < y2 <= h:
                items.append(dict(category_id=int(names[cid]), score=float(sc), xyxy=[x1, y1, x2, y2]))
        items.sort(key=lambda x: -x["score"])
        formatted[row["name"]] = items

    path = work / "validation_predictions.json"
    save_json(path, dict(
        schema_version=1,
        model=MODEL_NAME,
        architecture=ARCHITECTURE,
        split="val",
        dataset_id=audit["dataset_id"],
        split_id=audit["split_id"],
        training_provenance_verified=True,
        raw_conf_threshold=float(config["conf_threshold"]),
        inference_settings=dict(
            image_size=config["image_size"],
            image_size_mode="original",
            batch_size=config["batch_size"],
            max_detections=config["max_detections"],
            conf_threshold=config["conf_threshold"],
            nms_threshold=config["nms_threshold"],
            post_nms_iou=None,
            tta_hflip=False,
            unsharp_mask=dict(enabled=False, radius=1.5, percent=120, threshold=3),
            post_nms_policy="native_only",
            device=str(device),
        ),
        best_weights_path=str(Path(best_path).resolve()),
        best_weights_sha256=weight_hash,
        predictions=formatted,
    ))
    return path, weight_hash


def write_submission_and_info(destination, test_rows, test_dir, test_predictions, raw_ids, best_path, config, metrics, device):
    csv_rows = []
    for row in test_rows:
        w, h = float(row["width"]), float(row["height"])
        objs = test_predictions.get(row["name"]) or []
        if not objs:
            raise ValueError(f"예측이 비어 있는 테스트 사진이 있습니다: {row['name']}")
        for cid, sc, box in objs:
            x1 = min(max(0.0, box[0]), w)
            y1 = min(max(0.0, box[1]), h)
            x2 = min(max(0.0, box[2]), w)
            y2 = min(max(0.0, box[3]), h)
            if 0 <= cid < len(raw_ids) and 0.0 < sc <= 1.0 and 0.0 <= x1 < x2 <= w and 0.0 <= y1 < y2 <= h:
                csv_rows.append([len(csv_rows) + 1, row["image_id"], int(raw_ids[cid]), *xywh([x1, y1, x2, y2]), float(sc)])

    sub_path = destination / "submission.csv"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=destination,
            prefix=".submission-", suffix=".tmp", delete=False,
        ) as f:
            temporary = Path(f.name)
            writer = csv.writer(f)
            writer.writerow(["annotation_id", "image_id", "category_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h", "score"])
            writer.writerows(csv_rows)
        temporary.replace(sub_path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

    weight_hash = sha256_file(best_path)
    save_json(destination / "submission_info.json", dict(
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        source_run=str(destination.resolve()),
        model_name=MODEL_NAME,
        architecture=ARCHITECTURE,
        dataset_id=config.get("dataset_id"),
        split_id=config.get("split_id"),
        best_weights_path=str(Path(best_path).resolve()),
        best_weights_sha256=weight_hash,
        weights_path=str(Path(best_path).resolve()),
        weights_sha256=weight_hash,
        best_epoch=metrics.get("best_epoch"),
        selected_variant=metrics.get("selected_variant"),
        post_nms_iou=None,
        tta_hflip=False,
        unsharp_mask=dict(enabled=False, radius=1.5, percent=120, threshold=3),
        test_dir=str(test_dir),
        num_test_images=len(test_rows),
        num_predictions=len(csv_rows),
        conf_threshold=float(config.get("conf_threshold", 0.001)),
        max_detections=int(config.get("max_detections", 100)),
        device=str(device),
    ))
    return sub_path, len(csv_rows)


# ── 메인 학습 루프 ──────────────────────────────────────────────────────────
def train_and_evaluate(args):
    from time import perf_counter
    import numpy as np
    import torch
    from torch.utils.data import DataLoader

    names, audit, photo_rows = inspect_bundle(args.dataset_dir, args.split_csv)
    train_rows, val_rows = photo_rows["train"], photo_rows["val"]
    raw_ids = [int(names[i]) for i in range(len(names))]

    for split in ("train", "val"):
        p = audit["splits"][split]
        print(
            f"{split} | 사진 {p['images']}장 / 정답 {p['objects']}개 / {p['classes']}종 / "
            f"크기 {p['sizes']} / 출처 {audit['source_counts'][split]}",
            flush=True,
        )
    print(f"번호표 {len(names)}종 | split={audit['split_id'][:12]} | dataset={audit['dataset_id'][:12]}", flush=True)
    if args.audit_only:
        print("데이터셋 무결성 검사 완료 (--audit-only).", flush=True)
        return

    if not args.train_only:
        test_dir, test_rows = find_test_rows(args.test_dir, args.dataset_dir)
        print(f"대회 테스트 사진 {len(test_rows)}장 확인: {test_dir}", flush=True)

    device = select_device(args.device, torch)
    use_amp = bool(not args.no_amp and device.startswith("cuda"))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.startswith("cuda"):
        torch.cuda.manual_seed_all(args.seed)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    exp_id = f"{MODEL_NAME}_{stamp}"
    work = args.out.expanduser().resolve() / exp_id
    work.mkdir(parents=True, exist_ok=False)
    top_ckpt_dir = work / "top_checkpoints"
    top_ckpt_dir.mkdir(parents=True, exist_ok=True)

    save_json(work / "dataset_audit.json", audit)
    shutil.copyfile(audit["class_map_path"], work / "class_map.json")
    shutil.copyfile(audit["split_csv_path"], work / "dataset_split.csv")
    save_json(work / "classes.json", [dict(class_id=i, category_id=cid) for i, cid in enumerate(raw_ids)])

    stage_ious = tuple(float(x) for x in args.stage_ious.split(","))
    stage_loss_weights = tuple(float(x) for x in args.stage_loss_weights.split(","))
    if len(stage_ious) != 3 or len(stage_loss_weights) != 3:
        raise ValueError("--stage-ious와 --stage-loss-weights는 쉼표로 구분된 3개 값이어야 합니다.")

    long_side = max(train_rows[0]["width"], train_rows[0]["height"])
    cascade_args = dict(
        stage_ious=stage_ious,
        stage_loss_weights=stage_loss_weights,
        box_l1_beta=args.box_l1_beta,
        box_l1_weight=args.box_l1_weight,
        box_ciou_weight=args.box_ciou_weight,
        box_edge_weight=args.box_edge_weight,
        jitter_per_gt=args.jitter_per_gt,
    )
    augment_cfg = dict(
        enabled=not args.no_augment,
        scale=args.aug_scale,
        translate=args.aug_translate,
        brightness=args.aug_brightness,
        contrast=args.aug_contrast,
        saturation=args.aug_saturation,
        hue=args.aug_hue,
        fliplr=0.0,
        flipud=0.0,
    )

    config = dict(
        runner="pill_cascade_rcnn",
        model_name=MODEL_NAME,
        architecture=ARCHITECTURE,
        pretrained_weights=WEIGHTS_NAME,
        experiment_id=exp_id,
        dataset_mode="combined",
        dataset_root=str(args.dataset_dir.expanduser().resolve()),
        dataset_id=audit["dataset_id"],
        split_id=audit["split_id"],
        num_classes=len(names),
        image_size=long_side,
        image_size_mode="original",
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        effective_batch_size=args.batch_size * args.grad_accum,
        learning_rate=args.lr,
        backbone_lr_scale=args.backbone_lr_scale,
        min_lr=args.min_lr,
        warmup_epochs=args.warmup_epochs,
        weight_decay=args.weight_decay,
        trainable_backbone_layers=args.trainable_backbone_layers,
        amp=use_amp,
        ema_decay=args.ema_decay,
        soup_k=args.soup_k,
        cascade_config=cascade_args,
        augmentation=augment_cfg,
        conf_threshold=args.conf_threshold,
        nms_threshold=args.nms_threshold,
        max_detections=args.max_detections,
        post_nms_iou=None,
        tta_hflip=False,
        unsharp_mask=dict(enabled=False, radius=1.5, percent=120, threshold=3),
        best_metric="map75_95",
        seed=args.seed,
        device=device,
        gpu_name=torch.cuda.get_device_name(device) if device.startswith("cuda") else None,
        framework_version={p: version(p) for p in ("torch", "torchvision", "pycocotools")},
    )
    save_json(work / "config.json", config)

    print(
        f"\n[모델 구성] {ARCHITECTURE} | Stage IoUs={stage_ious} | Stage Weights={stage_loss_weights}\n"
        f"  trainable_backbone_layers={args.trainable_backbone_layers} | 원본 {train_rows[0]['width']}x{train_rows[0]['height']} | "
        f"AMP={'ON' if use_amp else 'OFF'} | 유효 배치 {args.batch_size}×{args.grad_accum}={args.batch_size * args.grad_accum}",
        flush=True,
    )
    print(
        f"[고-IoU 손실] jitter_per_gt={args.jitter_per_gt} | SharpSmoothL1(beta={args.box_l1_beta:.4f})×{args.box_l1_weight} + "
        f"CIoU×{args.box_ciou_weight} + EdgeL1×{args.box_edge_weight} | Class-Agnostic 4-ch Box Reg",
        flush=True,
    )
    print(f"[저장 폴더] {work}\n", flush=True)

    train_aug = None if args.no_augment else PillSafeAugment(
        scale=args.aug_scale, translate=args.aug_translate,
        brightness=args.aug_brightness, contrast=args.aug_contrast,
        saturation=args.aug_saturation, hue=args.aug_hue,
    )
    train_loader = DataLoader(
        PillDataset(train_rows, augment=train_aug),
        batch_size=args.batch_size, shuffle=True, collate_fn=detection_batch,
        num_workers=args.workers, pin_memory=device.startswith("cuda"),
    )
    val_loader = DataLoader(
        PillDataset(val_rows, augment=None),
        batch_size=args.batch_size, shuffle=False, collate_fn=detection_batch,
        num_workers=args.workers, pin_memory=device.startswith("cuda"),
    )

    model = build_cascade_rcnn(
        len(names),
        pretrained=True,
        trainable_backbone_layers=args.trainable_backbone_layers,
        conf_threshold=args.conf_threshold,
        nms_threshold=args.nms_threshold,
        max_detections=args.max_detections,
        cascade_args=cascade_args,
    ).to(device)

    backbone_params, head_params = [], []
    for pname, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if pname.startswith("backbone.body."):
            backbone_params.append(param)
        else:
            head_params.append(param)
    param_groups = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": args.lr * args.backbone_lr_scale, "name": "backbone"})
    param_groups.append({"params": head_params, "lr": args.lr, "name": "head"})
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, weight_decay=args.weight_decay)

    def lr_lambda(ep_idx):
        if args.warmup_epochs > 0 and ep_idx < args.warmup_epochs:
            return float(ep_idx + 1) / float(args.warmup_epochs)
        progress = (ep_idx - args.warmup_epochs) / max(1, args.epochs - args.warmup_epochs)
        progress = min(max(progress, 0.0), 1.0)
        min_ratio = args.min_lr / max(args.lr, 1e-12)
        return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    ema = ModelEMA(model, decay=args.ema_decay, tau=250.0) if args.ema_decay > 0 else None

    best_rank = None
    best_scores = None
    best_epoch = None
    best_source = None
    single_best_path = work / "single_best.pt"
    no_improve_epochs = 0
    top_k_entries = []

    csv_fields = [
        "epoch", "lr_head", "lr_backbone", "train_loss",
        "loss_s0_box", "loss_s1_box", "loss_s2_box", "loss_cls_sum", "loss_rpn",
        "raw_map75_95", "raw_ap95", "ema_map75_95", "ema_ap95",
        "map50", "map50_95", "map75_95", "ap95", "below95", "mean_iou",
        "precision", "recall", "best_variant_this_ep", "epoch_seconds",
    ]
    epoch_csv = work / "epoch_metrics.csv"
    train_start = perf_counter()
    epoch_durations = []

    for epoch in range(1, args.epochs + 1):
        ep_t0 = perf_counter()
        lr_head = float(optimizer.param_groups[-1]["lr"])
        lr_backbone = float(optimizer.param_groups[0]["lr"]) if len(optimizer.param_groups) > 1 else 0.0

        model.train()
        optimizer.zero_grad(set_to_none=True)
        sum_loss = sum_s0_box = sum_s1_box = sum_s2_box = sum_cls = sum_rpn = 0.0
        n_imgs = 0
        accum_steps = 0

        for step_idx, (images, targets, _) in enumerate(train_loader, 1):
            gpu_imgs = [img.to(device, non_blocking=True) for img in images]
            gpu_tgts = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in targets]

            with torch.amp.autocast("cuda", enabled=use_amp):
                loss_dict = model(gpu_imgs, gpu_tgts)
                loss = sum(loss_dict.values())

            loss_val = float(loss.detach().item())
            if not math.isfinite(loss_val):
                raise RuntimeError(f"epoch {epoch} step {step_idx}에서 손실이 발산(NaN/Inf)했습니다: {loss_dict}")

            def _val(key):
                v = loss_dict.get(key, 0.0)
                return float(v.detach().item() if hasattr(v, "detach") else v)

            bs = len(images)
            sum_loss += loss_val * bs
            sum_s0_box += _val("loss_s0_box") * bs
            sum_s1_box += _val("loss_s1_box") * bs
            sum_s2_box += _val("loss_s2_box") * bs
            sum_cls += (_val("loss_s0_cls") + _val("loss_s1_cls") + _val("loss_s2_cls")) * bs
            sum_rpn += (_val("loss_objectness") + _val("loss_rpn_box_reg")) * bs
            n_imgs += bs

            scaled_loss = loss / float(args.grad_accum)
            scaler.scale(scaled_loss).backward()
            accum_steps += 1

            if accum_steps >= args.grad_accum or step_idx == len(train_loader):
                if args.grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                accum_steps = 0
                if ema is not None:
                    ema.update(model)

        scheduler.step()

        raw_preds = predict_dataset(model, val_loader, device, use_amp=use_amp)
        raw_sc = evaluate_predictions(val_rows, raw_preds, len(names))

        if ema is not None and epoch >= 3:
            ema_preds = predict_dataset(ema.ema, val_loader, device, use_amp=use_amp)
            ema_sc = evaluate_predictions(val_rows, ema_preds, len(names))
            if score_rank_key(ema_sc) >= score_rank_key(raw_sc):
                chosen_sc, chosen_model, chosen_var = ema_sc, ema.ema, "ema"
            else:
                chosen_sc, chosen_model, chosen_var = raw_sc, model, "raw"
        else:
            ema_sc = None
            chosen_sc, chosen_model, chosen_var = raw_sc, model, "raw"

        cur_rank = score_rank_key(chosen_sc)
        is_new_best = best_rank is None or cur_rank > best_rank
        if is_new_best:
            best_rank = cur_rank
            best_scores = chosen_sc
            best_epoch = epoch
            best_source = chosen_var
            no_improve_epochs = 0
            torch.save(chosen_model.state_dict(), single_best_path)
        else:
            no_improve_epochs += 1

        if args.soup_k >= 2 and epoch >= max(5, args.warmup_epochs + 3):
            need_save = len(top_k_entries) < args.soup_k or cur_rank > top_k_entries[-1][0]
            if need_save:
                ckpt_p = top_ckpt_dir / f"ep_{epoch:03d}_{chosen_var}.pt"
                torch.save(chosen_model.state_dict(), ckpt_p)
                top_k_entries.append((cur_rank, epoch, chosen_var, ckpt_p))
                top_k_entries.sort(key=lambda x: x[0], reverse=True)
                while len(top_k_entries) > args.soup_k:
                    _, _, _, old_p = top_k_entries.pop()
                    old_p.unlink(missing_ok=True)

        ep_sec = perf_counter() - ep_t0
        epoch_durations.append(ep_sec)

        row_log = dict(
            epoch=epoch, lr_head=f"{lr_head:.8g}", lr_backbone=f"{lr_backbone:.8g}",
            train_loss=f"{sum_loss / max(1, n_imgs):.5f}",
            loss_s0_box=f"{sum_s0_box / max(1, n_imgs):.5f}",
            loss_s1_box=f"{sum_s1_box / max(1, n_imgs):.5f}",
            loss_s2_box=f"{sum_s2_box / max(1, n_imgs):.5f}",
            loss_cls_sum=f"{sum_cls / max(1, n_imgs):.5f}",
            loss_rpn=f"{sum_rpn / max(1, n_imgs):.5f}",
            raw_map75_95=f"{raw_sc['map75_95']:.6f}", raw_ap95=f"{raw_sc['ap95']:.6f}",
            ema_map75_95=f"{ema_sc['map75_95']:.6f}" if ema_sc else "",
            ema_ap95=f"{ema_sc['ap95']:.6f}" if ema_sc else "",
            map50=f"{chosen_sc['map50']:.6f}", map50_95=f"{chosen_sc['map50_95']:.6f}",
            map75_95=f"{chosen_sc['map75_95']:.6f}", ap95=f"{chosen_sc['ap95']:.6f}",
            below95=chosen_sc["below95"], mean_iou=f"{chosen_sc['mean_iou']:.6f}",
            precision=f"{chosen_sc['precision']:.6f}", recall=f"{chosen_sc['recall']:.6f}",
            best_variant_this_ep=chosen_var, epoch_seconds=f"{ep_sec:.2f}",
        )
        with epoch_csv.open("a" if epoch > 1 else "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=csv_fields)
            if epoch == 1:
                writer.writeheader()
            writer.writerow(row_log)

        star = " ★BEST" if is_new_best else f" (정체 {no_improve_epochs}/{args.patience})"
        ema_str = f" | ema75={ema_sc['map75_95']:.5f}" if ema_sc else ""
        print(
            f"ep {epoch:>2}/{args.epochs} | loss={sum_loss/max(1,n_imgs):.4f} "
            f"(s0={sum_s0_box/max(1,n_imgs):.3f}, s1={sum_s1_box/max(1,n_imgs):.3f}, s2={sum_s2_box/max(1,n_imgs):.3f}) | "
            f"mAP50={chosen_sc['map50']:.5f} | mAP75–95={chosen_sc['map75_95']:.6f} | AP95={chosen_sc['ap95']:.5f} | "
            f"실패={chosen_sc['below95']:>2}개 | IoU={chosen_sc['mean_iou']:.5f}{ema_str} [{chosen_var}] | "
            f"lr={lr_head:.2e} | {ep_sec:.1f}s{star}",
            flush=True,
        )

        if args.patience > 0 and no_improve_epochs >= args.patience:
            print(f"조기 종료 발동: {args.patience}에폭 연속 mAP75–95 미개선 (최고 epoch {best_epoch}).", flush=True)
            break

    total_train_sec = perf_counter() - train_start
    print(f"\n학습 종료 | 완료 {len(epoch_durations)}에폭 | 총 {format_elapsed(total_train_sec)} (평균 {sum(epoch_durations)/len(epoch_durations):.1f}s/ep)", flush=True)

    # ── Top-K Checkpoint Soup 비교 및 채택 ──
    final_best_path = work / "best_cascade_rcnn.pt"
    selected_variant = f"single_ep{best_epoch}_{best_source}"
    soup_info = None

    if args.soup_k >= 2 and len(top_k_entries) >= 2:
        soup_paths = [entry[3] for entry in top_k_entries]
        soup_epochs = [f"ep{entry[1]}({entry[2]})" for entry in top_k_entries]
        soup_state = average_state_dicts(soup_paths)
        soup_path = work / "soup_best.pt"
        torch.save(soup_state, soup_path)

        model.load_state_dict(soup_state)
        soup_preds = predict_dataset(model, val_loader, device, use_amp=use_amp)
        soup_sc = evaluate_predictions(val_rows, soup_preds, len(names))
        soup_info = dict(
            epochs=soup_epochs,
            scores=soup_sc,
            delta_map75_95=soup_sc["map75_95"] - best_scores["map75_95"],
            delta_mean_iou=soup_sc["mean_iou"] - best_scores["mean_iou"],
        )
        print(
            f"\n[Checkpoint Soup 비교] 결합 대상={soup_epochs}\n"
            f"  단일 Best ({selected_variant}) | mAP75–95={best_scores['map75_95']:.6f} | AP95={best_scores['ap95']:.6f} | 실패={best_scores['below95']}개 | IoU={best_scores['mean_iou']:.6f}\n"
            f"  Top-{len(top_k_entries)} Soup              | mAP75–95={soup_sc['map75_95']:.6f} | AP95={soup_sc['ap95']:.6f} | 실패={soup_sc['below95']}개 | IoU={soup_sc['mean_iou']:.6f}",
            flush=True,
        )
        adopt_soup = (
            score_rank_key(soup_sc) > score_rank_key(best_scores)
            or (best_scores["map75_95"] - soup_sc["map75_95"] <= 5e-5 and soup_sc["mean_iou"] > best_scores["mean_iou"])
        )
        if adopt_soup:
            shutil.copyfile(soup_path, final_best_path)
            best_scores = soup_sc
            selected_variant = f"soup_top{len(top_k_entries)}_" + "_".join(soup_epochs)
            print(f"  => Checkpoint Soup 채택! ({selected_variant})", flush=True)
        else:
            shutil.copyfile(single_best_path, final_best_path)
            print(f"  => 단일 Best 유지 ({selected_variant})", flush=True)
    else:
        shutil.copyfile(single_best_path, final_best_path)

    model.load_state_dict(torch.load(final_best_path, map_location="cpu", weights_only=True))
    model.to(device).eval()

    val_preds = predict_dataset(model, val_loader, device, use_amp=use_amp)
    final_scores = evaluate_predictions(val_rows, val_preds, len(names))
    speed_info = benchmark_inference_speed(model, val_rows, device, use_amp=use_amp)
    by_source = evaluate_by_source(val_rows, val_preds, len(names))

    print("\n[출처별 검증 진단 (테스트 도메인 = project1_data)]", flush=True)
    for src, info in by_source.items():
        print(
            f"  {src:<16} ({info['images']:>3}장 / {info['objects']:>4}객체) | "
            f"mAP75–95={info['map75_95']:.6f} | AP95={info['ap95']:.6f} | 실패={info['below95']}개 | 평균IoU={info['mean_iou']:.6f}",
            flush=True,
        )
    print(
        f"[추론 속도 벤치마크 (batch=1)] {speed_info['latency_ms_per_img']:.2f} ms/img ({speed_info['fps']:.2f} FPS) | "
        f"Params={speed_info['total_params_m']:.2f}M",
        flush=True,
    )

    val_pred_path, best_sha = save_wbf_compatible_val_preds(
        work, val_preds, val_rows, names, audit, config, final_best_path, device
    )

    metrics = dict(
        experiment_id=exp_id,
        model_name=MODEL_NAME,
        architecture=ARCHITECTURE,
        dataset_id=audit["dataset_id"],
        split_id=audit["split_id"],
        **final_scores,
        best_epoch=best_epoch,
        selected_variant=selected_variant,
        soup_info=soup_info,
        source_breakdown=by_source,
        speed_benchmark=speed_info,
        best_weights_path=str(final_best_path.resolve()),
        best_weights_sha256=best_sha,
        validation_predictions_path=str(val_pred_path.resolve()),
        num_eval_images=len(val_rows),
        num_val_classes=audit["splits"]["val"]["classes"],
        num_classes=len(names),
        train_batch_size=args.batch_size,
        effective_batch_size=args.batch_size * args.grad_accum,
        epochs_completed=len(epoch_durations),
        training_total_seconds=total_train_sec,
        epoch_seconds_mean=sum(epoch_durations) / len(epoch_durations),
        post_nms_iou=None,
        tta_hflip=False,
    )
    save_json(work / "metrics.json", metrics)

    print(
        f"\n=== 최종 검증 완료 ({selected_variant}) ===\n"
        f"  mAP50={final_scores['map50']:.6f} | mAP50–95={final_scores['map50_95']:.6f} | "
        f"mAP75–95={final_scores['map75_95']:.6f} | AP95={final_scores['ap95']:.6f} | "
        f"IoU<.95 실패={final_scores['below95']}개 | 평균IoU={final_scores['mean_iou']:.6f}",
        flush=True,
    )

    if args.train_only:
        print(f"학습 전용 종료 | 가중치: {final_best_path}", flush=True)
        return

    # ── 대회 테스트 842장 추론 및 WBF 호환 submission.csv 생성 ──
    print("\n[테스트 842장 추론 중...]", flush=True)
    test_loader = DataLoader(
        PillDataset(test_rows, augment=None),
        batch_size=args.batch_size, shuffle=False, collate_fn=detection_batch,
        num_workers=args.workers, pin_memory=device.startswith("cuda"),
    )
    test_preds = predict_dataset(model, test_loader, device, use_amp=use_amp)
    missing = [r for r in test_rows if not test_preds.get(r["name"])]
    if missing:
        model.roi_heads.score_thresh = 0.0
        retry_loader = DataLoader(
            PillDataset(missing, augment=None),
            batch_size=1, shuffle=False, collate_fn=detection_batch, num_workers=0,
        )
        retry_preds = predict_dataset(model, retry_loader, device, use_amp=use_amp)
        for r in missing:
            objs = retry_preds.get(r["name"]) or []
            if objs:
                test_preds[r["name"]] = [max(objs, key=lambda x: x[1])]

    sub_path, num_sub_rows = write_submission_and_info(
        work, test_rows, test_dir, test_preds, raw_ids, final_best_path, config, metrics, device
    )
    print(f"제출 CSV 생성 완료 | 사진 {len(test_rows)}장 / 예측 {num_sub_rows}개 | {sub_path}", flush=True)
    print(f"\n[WBF 앙상블 바로 연동] --run cascade={work}", flush=True)


def make_submission_only(run_dir, test_dir_arg, device_arg):
    import torch
    from torch.utils.data import DataLoader

    work = Path(run_dir).expanduser().resolve()
    config = json.loads((work / "config.json").read_text(encoding="utf-8-sig"))
    metrics = json.loads((work / "metrics.json").read_text(encoding="utf-8-sig"))
    class_map = json.loads((work / "class_map.json").read_text(encoding="utf-8-sig"))
    raw_ids = [int(class_map["yolo_to_original"][str(i)]) for i in range(int(config["num_classes"]))]

    best_path = work / "best_cascade_rcnn.pt"
    if not best_path.is_file():
        best_path = Path(metrics["best_weights_path"]).expanduser()
    if not best_path.is_file():
        raise FileNotFoundError(f"가중치를 찾을 수 없습니다: {best_path}")

    device = select_device(device_arg, torch)
    use_amp = bool(config.get("amp", True) and device.startswith("cuda"))

    model = build_cascade_rcnn(
        len(raw_ids),
        pretrained=False,
        trainable_backbone_layers=int(config.get("trainable_backbone_layers", 3)),
        conf_threshold=float(config.get("conf_threshold", 0.001)),
        nms_threshold=float(config.get("nms_threshold", 0.50)),
        max_detections=int(config.get("max_detections", 100)),
        cascade_args=config.get("cascade_config"),
    )
    model.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=True))
    model.to(device).eval()

    test_dir, test_rows = find_test_rows(test_dir_arg, work)
    loader = DataLoader(
        PillDataset(test_rows, augment=None),
        batch_size=int(config.get("batch_size", 2)), shuffle=False, collate_fn=detection_batch,
        num_workers=2, pin_memory=device.startswith("cuda"),
    )
    preds = predict_dataset(model, loader, device, use_amp=use_amp)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    dest = work / "submission_regenerated" / stamp if (work / "submission.csv").exists() else work
    dest.mkdir(parents=True, exist_ok=True)
    sub_path, n_rows = write_submission_and_info(dest, test_rows, test_dir, preds, raw_ids, best_path, config, metrics, device)
    print(f"제출 CSV 재생성 완료 | 사진 {len(test_rows)}장 / 예측 {n_rows}개 | {sub_path}", flush=True)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset-dir", type=Path, help="확장 데이터셋 폴더 (예: ./datasets_v4)")
    p.add_argument("--split-csv", type=Path, default=None, help="분할 CSV 직접 지정 (생략 시 자동 탐색)")
    p.add_argument("--test-dir", type=Path, default=None, help="대회 test_images 폴더 (생략 시 자동 탐색)")
    p.add_argument("--train-only", action="store_true", help="학습과 검증만 수행하고 테스트 추론은 생략")
    p.add_argument("--out", type=Path, default=Path("runs_combined_v4/cascade_rcnn"), help="결과 저장 상위 폴더")
    p.add_argument("--device", default="auto", help="학습/추론 장치 (예: cuda:0, auto)")

    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--audit-only", action="store_true", help="데이터셋 무결성 검사만 수행하고 종료")
    mode.add_argument("--make-submission", type=Path, metavar="실행폴더", help="완료된 실행의 가중치로 submission.csv 재생성")

    # 학습·스케줄링·배치 (RTX 3060 12GB 안전 기본값)
    p.add_argument("--epochs", type=int, default=60, help="최대 학습 에포크 (기본 60)")
    p.add_argument("--patience", type=int, default=15, help="mAP75–95 기준 조기 종료 대기 에포크 (기본 15, 0=OFF)")
    p.add_argument("--batch-size", "--batch", dest="batch_size", type=int, default=2, help="마이크로 배치 크기 (기본 2, 12GB 안전)")
    p.add_argument("--grad-accum", type=int, default=4, help="Gradient Accumulation 단계 수 (기본 4 -> 유효 배치 8)")
    p.add_argument("--workers", type=int, default=2, help="DataLoader 워커 수 (기본 2)")
    p.add_argument("--lr", type=float, default=2e-4, help="FPN·RPN·Cascade RoIHead 초기 학습률 (기본 2e-4)")
    p.add_argument("--backbone-lr-scale", type=float, default=0.2, help="ResNet50 백본 차등 LR 배율 (기본 0.2 -> 4e-5)")
    p.add_argument("--min-lr", type=float, default=1e-6, help="CosineAnnealingLR 최종 최소 학습률 (기본 1e-6)")
    p.add_argument("--warmup-epochs", type=int, default=2, help="Linear Warmup 에포크 (기본 2)")
    p.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW weight decay (기본 1e-4)")
    p.add_argument("--grad-clip", type=float, default=5.0, help="Gradient Clipping norm 상한 (기본 5.0)")
    p.add_argument("--trainable-backbone-layers", type=int, default=3, choices=(0, 1, 2, 3, 4, 5),
                   help="ResNet50 학습 가능 스테이지 수 (기본 3: layer2~4 학습, conv1+layer1 동결)")
    p.add_argument("--no-amp", action="store_true", help="CUDA AMP(fp16) 비활성화")
    p.add_argument("--seed", type=int, default=2028, help="난수 시드 (기본 2028, frcnn_v2와 다양성 확보)")

    # 3-Stage Cascade R-CNN 전용 옵션
    cas = p.add_argument_group("3-Stage Cascade R-CNN 고-IoU 옵션")
    cas.add_argument("--stage-ious", default="0.50,0.65,0.80",
                     help="Stage 0/1/2 양성 IoU 임계값 (기본 0.50,0.65,0.80 — AP95 특화)")
    cas.add_argument("--stage-loss-weights", default="1.0,0.75,0.50",
                     help="Stage 0/1/2 손실 가중치 (기본 1.0,0.75,0.50)")
    cas.add_argument("--jitter-per-gt", type=int, default=12, help="각 Stage별 GT당 주입할 지터 프로포절 수 (기본 12)")
    cas.add_argument("--box-l1-beta", type=float, default=1.0 / 30.0, help="Sharp SmoothL1 beta (기본 0.0333)")
    cas.add_argument("--box-l1-weight", type=float, default=2.0, help="Sharp SmoothL1 가중치 (기본 2.0)")
    cas.add_argument("--box-ciou-weight", type=float, default=2.5, help="픽셀 공간 CIoU 손실 가중치 (기본 2.5)")
    cas.add_argument("--box-edge-weight", type=float, default=1.0, help="정규화 4변 Edge-L1 손실 가중치 (기본 1.0)")

    # 강건성
    rob = p.add_argument_group("강건성(EMA / Checkpoint Soup) 옵션")
    rob.add_argument("--ema-decay", type=float, default=0.996, help="Model EMA 감쇠율 (기본 0.996, 0=OFF)")
    rob.add_argument("--soup-k", type=int, default=3, help="후반부 상위 K개 에포크 가중치 평균(Soup) (기본 3, 0=OFF)")

    # 알약 안전 증강
    aug = p.add_argument_group("알약 안전 미세 증강 (fliplr / unsharp 영구 금지)")
    aug.add_argument("--no-augment", action="store_true", help="모든 학습 증강 끄기")
    aug.add_argument("--aug-scale", type=float, default=0.05, help="미세 확대/축소 강도 (기본 0.05)")
    aug.add_argument("--aug-translate", type=float, default=0.02, help="미세 이동 비율 (기본 0.02)")
    aug.add_argument("--aug-brightness", type=float, default=0.15, help="밝기 지터 강도 (기본 0.15)")
    aug.add_argument("--aug-contrast", type=float, default=0.12, help="대비 지터 강도 (기본 0.12)")
    aug.add_argument("--aug-saturation", type=float, default=0.15, help="채도 지터 강도 (기본 0.15)")
    aug.add_argument("--aug-hue", type=float, default=0.005, help="색조 지터 강도 (기본 0.005)")

    p.add_argument("--conf-threshold", type=float, default=0.001, help="추론 최소 신뢰도 (기본 0.001)")
    p.add_argument("--nms-threshold", type=float, default=0.50, help="클래스별 NMS IoU 임계값 (기본 0.50)")
    p.add_argument("--max-detections", type=int, default=100, help="사진당 최대 탐지 상자 수 (기본 100)")

    args = p.parse_args(argv)
    if args.make_submission is None and args.dataset_dir is None:
        p.error("학습 또는 --audit-only 실행에는 --dataset-dir가 필요합니다.")
    if args.epochs < 1 or args.batch_size < 1 or args.grad_accum < 1:
        p.error("epochs, batch-size, grad-accum은 1 이상이어야 합니다.")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.make_submission is not None:
        make_submission_only(args.make_submission, args.test_dir, args.device)
        return
    train_and_evaluate(args)


if __name__ == "__main__":
    main()
