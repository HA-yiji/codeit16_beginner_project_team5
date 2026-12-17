#!/usr/bin/env python3
"""알약 객체 탐지 전용 다중 모델 WBF(Weighted Boxes Fusion) 정밀 앙상블 & 제출 생성기.

원본 학습 코드·가중치·검증 예측·기존 제출 파일을 절대 수정하지 않는다.
1) 저장된 validation_predictions.json을 사용해 GPU 추론 없이 1~3초 만에 WBF 검증 점수(mAP50, mAP50–95, mAP75–95, AP95)와
   단일 최고 모델 대비 상승폭을 계산하고, 필요 시 최적 모델 가중치 비율을 자동 탐색(--search-weights)한다.
2) 검증된 가중치 조합으로 대회 test_images(842장)를 추론(또는 기존 submission.csv 재사용)해 WBF 결합 submission.csv를 생성한다.
3) pill_error_analysis.py의 --predictions 옵션과 100% 호환되는 validation_predictions.json을 함께 저장해
   앙상블 전/후 픽셀 오차 및 실패 객체를 시각적으로 비교할 수 있다.

실행 예시 (Ubuntu 프로젝트 루트 ~/바탕화면/codeit_project):
  # [1] GPU 없이 2~3초 만에 검증셋 WBF 성능 확인 + 최적 가중치 자동 탐색
  .venv/bin/python YOLO_TEAM_START/pill_wbf_ensemble.py \
    --dataset-dir ./datasets_v4 \
    --run yolo26n=runs_combined_v4/yolo26n/yolo26n_20261211T074717131451Z \
    --run yolo26s=runs_combined_v4/yolo26s/yolo26s_20261214T024213403342Z \
    --search-weights \
    --out ./runs_wbf_v4

  # [2] 3개 이상 모델로 최적 가중치 탐색 + 대회 테스트 842장 WBF submission.csv 생성까지 한 번에 실행
  .venv/bin/python YOLO_TEAM_START/pill_wbf_ensemble.py \
    --dataset-dir ./datasets_v4 \
    --run yolo26n=runs_combined_v4/yolo26n/yolo26n_20261211T074717131451Z \
    --run yolo26s=runs_combined_v4/yolo26s/yolo26s_20261214T024213403342Z \
    --run yolo11s=runs_combined_v4/yolo11s/<실행폴더명> \
    --search-weights \
    --make-submission \
    --device cuda:0 \
    --out ./runs_wbf_v4

  # [3] 가중치를 직접 지정해 실행 (예: 1.0, 1.8, 1.8)
  .venv/bin/python YOLO_TEAM_START/pill_wbf_ensemble.py \
    --dataset-dir ./datasets_v4 \
    --run yolo26n=runs_combined_v4/yolo26n/yolo26n_20261211T074717131451Z:1.0 \
    --run yolo26s=runs_combined_v4/yolo26s/yolo26s_20261214T024213403342Z:1.8 \
    --run yolo11s=runs_combined_v4/yolo11s/<실행폴더명>:1.8 \
    --make-submission \
    --device cuda:0 \
    --out ./runs_wbf_v4
"""
import argparse
import bisect
import csv
import gc
import hashlib
import io
import itertools
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff", ".mpo"}


# ── 안전한 파일 저장 및 해시 ────────────────────────────────────────────────
def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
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


def sha256_file(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


# ── 데이터셋 점검 (pill_yolo_combined.py와 동일한 dataset_id / split_id 검증) ──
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
        if (not names or len(names) != len(cfg_names) or set(names) != set(range(len(names)))
                or len(set(names.values())) != len(names) or not all(v.isdecimal() for v in names.values())
                or int(cfg.get("nc", len(names))) != len(names)
                or names != reverse or {v: k for k, v in names.items()} != original):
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
    return path, rows


def combined_boxes(content, path, num_classes):
    boxes, seen = [], set()
    tol = 0.00005
    for number, line in enumerate(content.decode("utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        cls, cx, cy, width, height = map(float, line.split())
        if (not cls.is_integer() or not 0 <= cls < num_classes
                or not all(math.isfinite(n) for n in (cx, cy, width, height))
                or not (0 < width <= 1 + tol and 0 < height <= 1 + tol)
                or min(cx - width / 2, cy - height / 2) < -tol
                or max(cx + width / 2, cy + height / 2) > 1 + tol):
            raise ValueError(f"{path}:{number}: 잘못된 라벨 행: {line}")
        box = (int(cls), cx, cy, width, height)
        if box not in seen:
            boxes.append(box)
            seen.add(box)
    return boxes


def inspect_val_bundle(root, split_csv=None):
    """데이터셋의 dataset_id, split_id를 계산하고 검증(val) 정답 상자(원본 category_id, xyxy)를 읽는다."""
    from PIL import Image

    root = Path(root).expanduser().resolve()
    names = combined_class_names(root)
    split_csv, rows = read_combined_split(root, split_csv)
    sample_hashes, matched, image_hashes = [], set(), {}
    val_rows = []

    for split in ("train", "val"):
        image_dir, label_dir = root / "images" / split, root / "labels" / split
        if not image_dir.is_dir() or not label_dir.is_dir():
            raise FileNotFoundError(f"사진·라벨 폴더 없음: {image_dir} / {label_dir}")
        labels = {p.relative_to(label_dir) for p in label_dir.rglob("*.txt") if p.is_file()}
        images = sorted(p for p in image_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        for image in images:
            relative = image.relative_to(image_dir)
            key = image.stem
            if key not in rows:
                candidates = [stem for stem in rows if key.endswith(stem)]
                if len(candidates) != 1:
                    raise ValueError(f"분할표 파일명 연결 실패: {image.name}")
                key = candidates[0]
            expected, _, source = rows[key]
            if split != expected or key in matched:
                raise ValueError(f"분할 불일치 또는 중복 연결: {image}")
            matched.add(key)
            label = relative.with_suffix(".txt")
            if label not in labels:
                raise FileNotFoundError(f"짝 라벨 없음: {label_dir / label}")
            labels.remove(label)
            content = image.read_bytes()
            img_hash = hashlib.sha256(content).hexdigest()
            prior = image_hashes.setdefault(img_hash, (split, image.name))
            if prior[0] != split:
                raise ValueError(f"학습·검증 중복 이미지: {prior[1]} / {image.name}")
            label_bytes = (label_dir / label).read_bytes()
            if split == "val":
                with Image.open(io.BytesIO(content)) as opened:
                    img_w, img_h = opened.size
                boxes = combined_boxes(label_bytes, label_dir / label, len(names))
                xyxy = [[max(0.0, cx - w / 2) * img_w, max(0.0, cy - h / 2) * img_h,
                         min(1.0, cx + w / 2) * img_w, min(1.0, cy + h / 2) * img_h]
                        for _, cx, cy, w, h in boxes]
                val_rows.append(dict(
                    name=image.name,
                    path=image,
                    width=img_w,
                    height=img_h,
                    category_ids=[int(names[box[0]]) for box in boxes],
                    boxes=xyxy,
                ))
            sample_hashes.append((source, relative.as_posix(), img_hash, hashlib.sha256(label_bytes).hexdigest()))
        if labels:
            raise ValueError(f"{label_dir}에 짝이 없는 라벨 {len(labels)}개가 있습니다.")

    def digest(obj):
        return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()

    split_id = digest(sorted(rows.values()))
    dataset_id = digest([split_id, names, sorted(sample_hashes)])
    audit = dict(dataset_root=str(root), split_id=split_id, dataset_id=dataset_id,
                 num_classes=len(names), num_val_images=len(val_rows),
                 num_val_objects=sum(len(r["boxes"]) for r in val_rows))
    return names, audit, val_rows


# ── WBF (Weighted Boxes Fusion) 핵심 엔진 ──────────────────────────────────
def box_iou_xyxy(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def xywh(box):
    x1, y1, x2, y2 = box
    return [x1, y1, x2 - x1, y2 - y1]


def wbf_fuse_image(per_model_objects, weights, width, height, *,
                   iou_thr=0.55, score_power=1.0, skip_box_thr=0.0, max_det=100):
    """한 이미지의 다중 모델 예측 [{category_id, score, xyxy}, ...] 목록을 원본 픽셀 좌표에서 WBF 결합한다.

    - 같은 category_id이면서 클러스터 평균 상자와 IoU >= iou_thr이고 아직 해당 모델이 클러스터에 없으면 병합한다.
    - 병합된 상자의 네 경계(x1, y1, x2, y2)는 (score ** score_power) * model_weight 가중 평균으로 계산한다.
    - 클러스터 최종 점수는 sum(score * model_weight) / sum(all_model_weights) 로 계산하여
      모두가 동의한 상자의 순위를 최상위로 유지하고 단일 모델의 저신뢰도 노이즈 상자는 자연스럽게 감쇠시킨다.
    """
    total_weight = float(sum(weights))
    if total_weight <= 0:
        raise ValueError("WBF 모델 가중치 합은 0보다 커야 합니다.")

    tagged = []
    for model_idx, (objects, weight) in enumerate(zip(per_model_objects, weights, strict=True)):
        if weight <= 0:
            continue
        for item in objects:
            score = float(item["score"])
            if score < skip_box_thr or score <= 0:
                continue
            tagged.append((model_idx, int(item["category_id"]), score, float(weight), [float(v) for v in item["xyxy"]]))

    # 가중 신뢰도가 높은 상자부터 클러스터 중심을 형성한다.
    tagged.sort(key=lambda entry: -(entry[2] * entry[3]))
    clusters = []

    for model_idx, cid, score, weight, bbox in tagged:
        best_cluster = None
        best_iou = iou_thr
        for cluster in clusters:
            if cluster["cid"] != cid or model_idx in cluster["models"]:
                continue
            iou = box_iou_xyxy(bbox, cluster["box"])
            if iou >= best_iou:
                best_iou = iou
                best_cluster = cluster
        if best_cluster is None:
            clusters.append(dict(
                cid=cid,
                models={model_idx},
                items=[(score, weight, bbox)],
                box=list(bbox),
            ))
        else:
            best_cluster["models"].add(model_idx)
            best_cluster["items"].append((score, weight, bbox))
            denom = sum((s ** score_power) * w for s, w, _ in best_cluster["items"])
            if denom > 0:
                best_cluster["box"] = [
                    sum((s ** score_power) * w * b[k] for s, w, b in best_cluster["items"]) / denom
                    for k in range(4)
                ]

    fused = []
    w_lim, h_lim = float(width), float(height)
    for cluster in clusters:
        fused_score = min(1.0, sum(s * w for s, w, _ in cluster["items"]) / total_weight)
        x1, y1, x2, y2 = cluster["box"]
        x1 = min(max(0.0, x1), w_lim)
        y1 = min(max(0.0, y1), h_lim)
        x2 = min(max(0.0, x2), w_lim)
        y2 = min(max(0.0, y2), h_lim)
        if 0 < fused_score <= 1.0 and 0 <= x1 < x2 <= w_lim and 0 <= y1 < y2 <= h_lim:
            fused.append(dict(category_id=cluster["cid"], score=fused_score, xyxy=[x1, y1, x2, y2]))

    fused.sort(key=lambda item: -item["score"])
    return fused[:max_det]


def class_agnostic_post_nms(objects, iou_threshold):
    """한 사진의 [{category_id, score, xyxy}, ...]에서 클래스와 무관하게 IoU >= iou_threshold로 포개진 중복 상자를 억제한다.

    알약 촬영 환경에서는 두 알약이 IoU 0.80~0.85 이상으로 완전히 포개지지 않으므로,
    WBF 결합 후 한 알약 위치에 다른 모델이 남긴 오분류 유령 상자(extra_wrong_class)를 깨끗이 제거한다.
    """
    if iou_threshold is None or len(objects) < 2:
        return list(objects)
    ordered = sorted(objects, key=lambda item: -float(item["score"]))
    kept = []
    for cand in ordered:
        if any(box_iou_xyxy(cand["xyxy"], prev["xyxy"]) >= iou_threshold for prev in kept):
            continue
        kept.append(cand)
    return kept


def fuse_dataset_predictions(image_rows, model_pred_maps, weights, *,
                             iou_thr=0.55, score_power=1.0, skip_box_thr=0.0, max_det=100, post_nms_iou=None):
    """전체 이미지 목록에 대해 다중 모델 예측을 WBF 결합하고 선택적으로 클래스 무관 Post-NMS를 적용한다."""
    fused_by_image = {}
    for row in image_rows:
        name = row["name"]
        per_model = [pred_map[name] for pred_map in model_pred_maps]
        fused = wbf_fuse_image(
            per_model, weights, row["width"], row["height"],
            iou_thr=iou_thr, score_power=score_power, skip_box_thr=skip_box_thr, max_det=max_det,
        )
        if post_nms_iou is not None:
            fused = class_agnostic_post_nms(fused, post_nms_iou)
        fused_by_image[name] = fused
    return fused_by_image


# ── COCO 채점기 (101-pt 정밀 고속 채점기 + pycocotools 100% 일치) ────────────
class FastCocoScorer:
    """검증셋 GT 인덱스를 한 번만 구축해 수천 번의 WBF 가중치 탐색을 초고속(밀리초 단위)으로 채점한다.

    pycocotools.COCOeval(bbox, maxDets=100, 101-point interpolation)과 소수점 10자리까지 완전히 동일한
    AP50, mAP50–95, mAP75–95, AP95를 계산한다.
    """

    def __init__(self, val_rows, allowed_category_ids):
        self.val_rows = val_rows
        self.allowed_category_ids = set(allowed_category_ids)
        self.iou_thrs = tuple(round(0.5 + 0.05 * i, 10) for i in range(10))
        self.rec_thrs = tuple(round(0.01 * i, 10) for i in range(101))
        self.cats = sorted({cid for r in val_rows for cid in r["category_ids"]})
        self.gts_by_cat = {}
        self.n_gt_by_cat = {}
        for cat in self.cats:
            by_img = {}
            total = 0
            for r in val_rows:
                boxes = [b for cid, b in zip(r["category_ids"], r["boxes"], strict=True) if cid == cat]
                if boxes:
                    by_img[r["name"]] = boxes
                    total += len(boxes)
            self.gts_by_cat[cat] = by_img
            self.n_gt_by_cat[cat] = total

    def score(self, predictions_by_image):
        below95 = 0
        ious = []
        dets_by_cat = {cat: [] for cat in self.cats}

        for row in self.val_rows:
            name = row["name"]
            preds = predictions_by_image[name][:100]
            for cid, gt_box in zip(row["category_ids"], row["boxes"], strict=True):
                best_sc = -1.0
                best_iou = 0.0
                for p in preds:
                    if p["category_id"] == cid:
                        iou = box_iou_xyxy(gt_box, p["xyxy"])
                        if iou >= 0.5 and p["score"] > best_sc:
                            best_sc = p["score"]
                            best_iou = iou
                if best_sc < 0.0:
                    below95 += 1
                else:
                    ious.append(best_iou)
                    if best_iou < 0.95:
                        below95 += 1

            for p in preds:
                cid = int(p["category_id"])
                if cid not in self.allowed_category_ids:
                    raise ValueError(f"허용되지 않은 category_id 예측: {cid}")
                if cid in dets_by_cat:
                    dets_by_cat[cid].append((float(p["score"]), name, p["xyxy"]))

        mean_iou = sum(ious) / len(ious) if ious else 0.0
        num_cats = len(self.cats)
        if not num_cats:
            return dict(map50=0.0, map50_95=0.0, map75_95=0.0, ap95=0.0, below95=below95, mean_iou=mean_iou)

        iou_thrs = self.iou_thrs
        rec_thrs = self.rec_thrs
        row_sums = [0.0] * 10

        for cat in self.cats:
            n_gt = self.n_gt_by_cat[cat]
            all_dets = dets_by_cat[cat]
            if not all_dets:
                continue
            # COCOeval(mergesort, stable)과 동일하게 점수 내림차순 정렬
            all_dets.sort(key=lambda x: -x[0])
            gts_by_img = self.gts_by_cat[cat]
            n_dets = len(all_dets)

            # 각 detection과 해당 이미지 내 동일 클래스 GT들과의 IoU를 1회만 계산해 10개 threshold에서 재사용
            det_gt_ious = []
            for _, img_name, dbox in all_dets:
                gt_boxes = gts_by_img.get(img_name)
                if not gt_boxes:
                    det_gt_ious.append(None)
                else:
                    det_gt_ious.append([box_iou_xyxy(dbox, gbox) for gbox in gt_boxes])

            for t_idx, thr in enumerate(iou_thrs):
                matched = {img_name: [False] * len(gboxes) for img_name, gboxes in gts_by_img.items()}
                tp_cum = [0.0] * n_dets
                fp_cum = [0.0] * n_dets
                t_acc = 0.0
                f_acc = 0.0
                for d_i, (_, img_name, _) in enumerate(all_dets):
                    ious_list = det_gt_ious[d_i]
                    best_g = -1
                    if ious_list is not None:
                        best_iou = thr
                        m_flags = matched[img_name]
                        for g_i, iou_val in enumerate(ious_list):
                            if not m_flags[g_i] and iou_val >= best_iou:
                                best_iou = iou_val
                                best_g = g_i
                        if best_g >= 0:
                            m_flags[best_g] = True
                    if best_g >= 0:
                        t_acc += 1.0
                    else:
                        f_acc += 1.0
                    tp_cum[d_i] = t_acc
                    fp_cum[d_i] = f_acc

                if t_acc == 0.0:
                    continue
                inv_gt = 1.0 / n_gt
                rec = [t * inv_gt for t in tp_cum]
                prec = [t / (t + f) for t, f in zip(tp_cum, fp_cum)]
                for i in range(n_dets - 1, 0, -1):
                    if prec[i] > prec[i - 1]:
                        prec[i - 1] = prec[i]
                q_sum = 0.0
                for rt in rec_thrs:
                    pi = bisect.bisect_left(rec, rt)
                    if pi < n_dets:
                        q_sum += prec[pi]
                row_sums[t_idx] += q_sum / 101.0

        row_means = [s / num_cats for s in row_sums]
        return dict(
            map50=row_means[0],
            map50_95=sum(row_means) / 10.0,
            map75_95=sum(row_means[5:]) / 5.0,
            ap95=row_means[9],
            below95=below95,
            mean_iou=mean_iou,
        )


def score_predictions_coco(val_rows, predictions_by_image, allowed_category_ids, *, scorer=None):
    """팀 공식 채점과 동일한 COCO bbox mAP50, mAP50–95, mAP75–95, AP95 및 IoU<0.95 실패 객체 수를 계산한다."""
    if scorer is not None:
        return scorer.score(predictions_by_image)
    return FastCocoScorer(val_rows, allowed_category_ids).score(predictions_by_image)


# ── 실행 폴더 파싱 및 저장된 검증 예측 로드 ──────────────────────────────────
def parse_run_spec(raw):
    """[별칭=]실행폴더[:가중치] 형식을 파싱한다."""
    text = raw.strip()
    alias = None
    if "=" in text:
        alias, text = text.split("=", 1)
        alias = alias.strip()
        if not alias:
            raise argparse.ArgumentTypeError(f"--run 별칭이 비어 있습니다: {raw}")
    weight = None
    # Windows 드라이브 문자(C:\)와 구분하여 끝의 :숫자 가중치만 분리
    if ":" in text:
        left, right = text.rsplit(":", 1)
        try:
            parsed_w = float(right)
            if math.isfinite(parsed_w) and parsed_w >= 0 and left.strip():
                text = left.strip()
                weight = parsed_w
        except ValueError:
            pass
    path = Path(text).expanduser().resolve()
    return alias, path, weight


def load_verified_run(alias, run_path, weight, names, audit, val_rows):
    """완료된 YOLO 실행 폴더의 메타데이터, best.pt 해시, validation_predictions.json을 철저히 검증해 읽는다."""
    if not run_path.is_dir():
        raise FileNotFoundError(f"실행 폴더를 찾을 수 없습니다: {run_path}")
    config_path = run_path / "config.json"
    metrics_path = run_path / "metrics.json"
    cache_path = run_path / "validation_predictions.json"
    class_map_path = run_path / "class_map.json"
    for req in (config_path, metrics_path, cache_path, class_map_path):
        if not req.is_file():
            raise FileNotFoundError(f"{run_path}에 필수 파일이 없습니다: {req.name}")

    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    metrics = json.loads(metrics_path.read_text(encoding="utf-8-sig"))
    cache = json.loads(cache_path.read_text(encoding="utf-8-sig"))
    mapping = json.loads(class_map_path.read_text(encoding="utf-8-sig"))

    for key in ("dataset_id", "split_id"):
        for doc_name, doc in (("config.json", config), ("metrics.json", metrics), ("validation_predictions.json", cache)):
            if doc.get(key) != audit[key]:
                raise ValueError(f"{run_path} ({doc_name})의 {key}가 현재 데이터셋과 다릅니다! 동일한 데이터·분할 모델만 앙상블할 수 있습니다.")

    raw_ids = {int(i): str(v) for i, v in mapping["yolo_to_original"].items()}
    if raw_ids != names:
        raise ValueError(f"{run_path}: class_map.json이 현재 데이터셋 번호표와 다릅니다.")

    best_pt = run_path / "fit" / "weights" / "best.pt"
    if not best_pt.is_file():
        best_pt = Path(metrics.get("best_weights_path") or best_pt).expanduser()
    if not best_pt.is_file():
        raise FileNotFoundError(f"{run_path}: 최고 가중치 best.pt를 찾을 수 없습니다: {best_pt}")

    actual_sha = sha256_file(best_pt)
    if cache.get("best_weights_sha256") and cache["best_weights_sha256"] != actual_sha:
        raise ValueError(f"{run_path}: validation_predictions.json의 가중치 해시와 현재 best.pt 해시가 다릅니다.")

    preds = cache.get("predictions")
    expected_names = {r["name"] for r in val_rows}
    if not isinstance(preds, dict) or set(preds) != expected_names:
        raise ValueError(f"{run_path}: validation_predictions.json의 이미지 목록이 현재 검증셋({len(expected_names)}장)과 다릅니다.")

    allowed_cats = {int(v) for v in names.values()}
    cleaned_preds = {}
    for row in val_rows:
        items = []
        for entry in preds[row["name"]]:
            cid, sc, box = int(entry["category_id"]), float(entry["score"]), [float(v) for v in entry["xyxy"]]
            x1, y1, x2, y2 = box
            if cid not in allowed_cats or not (0 < sc <= 1) or not (0 <= x1 < x2 <= row["width"] and 0 <= y1 < y2 <= row["height"]):
                raise ValueError(f"{run_path}: 잘못된 검증 예측 항목 ({row['name']}): {entry}")
            items.append(dict(category_id=cid, score=sc, xyxy=box))
        items.sort(key=lambda x: -x["score"])
        cleaned_preds[row["name"]] = items

    resolved_alias = alias or f"{config.get('model_name', run_path.parent.name)}_{run_path.name[-13:-1]}"
    return dict(
        alias=resolved_alias,
        model_name=str(config.get("model_name", "yolo")),
        run_dir=run_path,
        best_pt=best_pt.resolve(),
        best_sha256=actual_sha,
        config=config,
        metrics=metrics,
        raw_ids={int(k): int(v) for k, v in raw_ids.items()},
        val_predictions=cleaned_preds,
        requested_weight=weight,
    )


# ── 에이스 모델 기준 + 과적합 방지(Effective N / Parsimony) 가중치 자동 탐색 ──
def _normalize_weight_key(weights_tuple):
    pos = [w for w in weights_tuple if w > 0]
    if not pos:
        return None
    s = sum(weights_tuple)
    return tuple(round(w / s, 5) for w in weights_tuple)


def _effective_ensemble_size(weights_tuple):
    """유효 참여 모델 수 N_eff = (sum w)^2 / sum(w^2).

    균등 4모델이면 4.0, 1:5:3:5면 ~3.30, 한 모델 몰빵이면 1.0이 된다.
    검증셋 점수가 사실상 동점일 때 N_eff가 높은(다양성이 살아 있는) 조합을 우선해 LB 과적합을 막는다.
    """
    s = sum(weights_tuple)
    if s <= 0:
        return 0.0
    sq = sum(w * w for w in weights_tuple)
    return (s * s) / sq if sq > 0 else 0.0


def _pretty_scale_weights(weights_tuple):
    """0(제외 모델)은 0.0으로 유지하고, 양수 최소 가중치가 1.0이 되도록 깔끔한 비율로 환산한다."""
    pos = [w for w in weights_tuple if w > 0]
    if not pos:
        raise ValueError("모든 모델의 가중치가 0입니다.")
    base = min(pos)
    return [0.0 if w <= 0 else round(w / base, 4) for w in weights_tuple]


def rank_single_models(models, single_scores, metric_target="map75_95"):
    """단일 모델 성적순으로 서열(1위=에이스 Anchor)을 매긴다."""
    primary = "map75_95" if metric_target == "map75_95" else "map50_95"
    secondary = "map50_95" if primary == "map75_95" else "map75_95"
    ranked_indices = sorted(
        range(len(models)),
        key=lambda idx: (
            round(single_scores[models[idx]["alias"]][primary], 8),
            round(single_scores[models[idx]["alias"]][secondary], 8),
            round(single_scores[models[idx]["alias"]]["ap95"], 8),
            -single_scores[models[idx]["alias"]]["below95"],
            round(single_scores[models[idx]["alias"]]["mean_iou"], 8),
        ),
        reverse=True,
    )
    return ranked_indices


def search_optimal_weights(
    val_rows, models, allowed_cats, single_scores, *,
    iou_thr, score_power, skip_box_thr, max_det, post_nms_iou, metric_target,
    allow_zero_weight=True, max_weight_ratio=6.0, scorer=None,
):
    """에이스(단일 1위) 기준 전역 격자 탐색 + 검증셋 과적합 방지(Parsimony / Effective-N) 선택기.

    [과적합 방지 4중 안전장치]
    1) 에이스 보호(Ace Anchor): 단일 검증 1위 모델은 절대 0으로 꺼지지 않으며, 최소 중앙값 이상의 비중을 유지해
       약체 모델끼리 우연히 검증셋 아귀가 맞는 역전 현상을 원천 차단한다.
    2) 비율 상한(Max Ratio Cap, 기본 6:1): 1:15 같은 극단적 배율을 막아 앙상블의 분산 감소 효과를 보존한다.
    3) 거친 이산 격자 우선(Coarse-only + Significant Zoom-in):
       1단계에서는 {0, 1, 2, 3, 4, 5, 6} 위주의 깔끔한 정수/반정수 비율만 탐색하고,
       2단계 미세 조정(±0.5)은 목표 지표(mAP75–95)가 최소 +0.00005 이상 실질 상승할 때만 채택한다.
       (검증셋 1~2박스 순위 장난으로 인한 소수점 과적합 방지)
    4) 동점 구간 다양성 우선(Tolerance Parsimony): 최고점과 사실상 동점(mAP 차이 <= 1e-6)인 후보들 중에서는
       참여 모델 유효 수(N_eff)가 가장 크고 평균 IoU가 높은(가장 고르게 섞인) 가중치를 최종 선택한다.
    """
    n = len(models)
    pred_maps = [m["val_predictions"] for m in models]
    fast_scorer = scorer or FastCocoScorer(val_rows, allowed_cats)

    ranked_idx = rank_single_models(models, single_scores, metric_target)
    ace_idx = ranked_idx[0]
    ace_alias = models[ace_idx]["alias"]

    primary = "map75_95" if metric_target == "map75_95" else "map50_95"
    secondary = "map50_95" if primary == "map75_95" else "map75_95"

    evaluated = {}  # norm_key -> (representative_weights, score_dict)

    def is_valid_combo(w_tuple):
        # 최소 2개 모델 이상 활성(단일 모델 몰빵은 단일 최고점과 별도 비교) & 에이스 모델 필수 포함
        active = [w for w in w_tuple if w > 0]
        if len(active) < 2:
            return False
        if w_tuple[ace_idx] <= 0:
            return False
        # 에이스 모델 가중치가 전체 최대 가중치의 절반 미만으로 밀려나는 비정상 역전 조합 차단
        max_w = max(active)
        min_w = min(active)
        if w_tuple[ace_idx] < max_w * 0.5 - 1e-9:
            return False
        # 활성 모델 간 최대/최소 배율 상한 (과적합 방지)
        if max_w / min_w > max_weight_ratio + 1e-9:
            return False
        return True

    def evaluate(weights_tuple):
        norm_key = _normalize_weight_key(weights_tuple)
        if norm_key is None:
            return None
        if norm_key in evaluated:
            return evaluated[norm_key][1]
        fused = fuse_dataset_predictions(
            val_rows, pred_maps, weights_tuple,
            iou_thr=iou_thr, score_power=score_power, skip_box_thr=skip_box_thr,
            max_det=max_det, post_nms_iou=post_nms_iou,
        )
        sc = fast_scorer.score(fused)
        evaluated[norm_key] = (tuple(_pretty_scale_weights(weights_tuple)), sc)
        return sc

    def strict_metric_key(sc):
        return (
            round(sc[primary], 7),
            round(sc[secondary], 7),
            round(sc["ap95"], 7),
            -sc["below95"],
            round(sc["mean_iou"], 7),
        )

    def select_robust_best(pool_keys):
        """최고 mAP 달성 후보군 중 사실상 동점(1e-6 이내)이면 유효 모델 수(N_eff)가 가장 큰 안정적 가중치를 고른다."""
        best_primary = max(evaluated[k][1][primary] for k in pool_keys)
        near_top = [k for k in pool_keys if best_primary - evaluated[k][1][primary] <= 1e-6]
        best_key = max(
            near_top,
            key=lambda k: (
                round(evaluated[k][1][secondary], 6),
                round(evaluated[k][1]["ap95"], 6),
                -evaluated[k][1]["below95"],
                round(_effective_ensemble_size(evaluated[k][0]), 4),  # 다양성(과적합 방지) 우선!
                round(evaluated[k][1]["mean_iou"], 6),
            ),
        )
        return evaluated[best_key]

    # 균등 가중치(1:1:...:1) 항상 먼저 평가
    equal_w = tuple(1.0 for _ in range(n))
    evaluate(equal_w)

    zero_opt = (0.0,) if allow_zero_weight and n >= 3 else ()
    if n <= 4:
        # 2~4모델: 0(약체 제외 허용) + 깔끔한 정수 격자 {1..6} 전체 탐색 (소수점 과적합 차단 & 초고속 평가)
        coarse_1d = zero_opt + (1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0) if n <= 3 else zero_opt + (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
        valid_combos = []
        seen_coarse = set()
        for combo in itertools.product(coarse_1d, repeat=n):
            if not is_valid_combo(combo):
                continue
            nk = _normalize_weight_key(combo)
            if nk not in seen_coarse:
                seen_coarse.add(nk)
                valid_combos.append(combo)
        print(f"가중치 전역 탐색 시작 | 모델 {n}개 | 에이스={ace_alias} | 고유 유효 비율 {len(valid_combos)}개 평가 중...", flush=True)
        for combo in valid_combos:
            evaluate(combo)
    else:
        # 5개 이상 모델: 에이스 중심 다중 시드(Multi-start) + 1축/2축 동시 탐색으로 로컬 미니마 탈출
        coarse_1d = zero_opt + (1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0)
        seeds = [equal_w]
        # 시드 1: 단일 서열 기반 차등 가중치 (1위=5, 2위=4, 3위=3, 4위=2, 나머지=1)
        rank_w = [1.0] * n
        for pos_rank, m_idx in enumerate(ranked_idx):
            rank_w[m_idx] = float(max(1, 5 - pos_rank))
        seeds.append(tuple(rank_w))
        # 시드 2: 상위 3개 에이스만 집중 (나머지 1.0 또는 0.0)
        top3_w = [3.0 if idx in ranked_idx[:3] else 1.0 for idx in range(n)]
        top3_w[ace_idx] = 5.0
        seeds.append(tuple(top3_w))
        if allow_zero_weight:
            prune_w = [3.0 if idx in ranked_idx[:3] else 0.0 for idx in range(n)]
            prune_w[ace_idx] = 5.0
            seeds.append(tuple(prune_w))

        print(f"가중치 다중 시드 탐색 시작 | 모델 {n}개 | 에이스={ace_alias} | 초기 시드 {len(seeds)}개...", flush=True)
        for s in seeds:
            if is_valid_combo(s):
                evaluate(s)

        for _ in range(3):
            cur_w, cur_sc = select_robust_best(list(evaluated.keys()))
            improved = False
            # 1축 변경 + 에이스 대비 쌍방향(2개 모델 동시) 변경
            for idx in range(n):
                for val in coarse_1d:
                    trial = list(cur_w)
                    trial[idx] = val
                    t_tuple = tuple(trial)
                    if is_valid_combo(t_tuple):
                        sc = evaluate(t_tuple)
                        if sc is not None and strict_metric_key(sc) > strict_metric_key(cur_sc):
                            cur_w, cur_sc = tuple(_pretty_scale_weights(t_tuple)), sc
                            improved = True
            for i, j in itertools.combinations(range(n), 2):
                for vi in (0.0, 1.0, 2.0, 3.0, 5.0) if allow_zero_weight else (1.0, 2.0, 3.0, 5.0):
                    for vj in (1.0, 2.0, 3.0, 5.0):
                        trial = list(cur_w)
                        trial[i], trial[j] = vi, vj
                        t_tuple = tuple(trial)
                        if is_valid_combo(t_tuple):
                            sc = evaluate(t_tuple)
                            if sc is not None and strict_metric_key(sc) > strict_metric_key(cur_sc):
                                cur_w, cur_sc = tuple(_pretty_scale_weights(t_tuple)), sc
                                improved = True
            if not improved:
                break

    coarse_keys = list(evaluated.keys())
    coarse_best_w, coarse_best_sc = select_robust_best(coarse_keys)

    # [2단계 미세 줌인] 1단계 상위 3개 비율 주변 ±0.5만 탐색하되,
    # 목표 mAP가 +0.00005 이상 '실질 상승'할 때만 채택 (소수점 과적합 방지!)
    top_coarse_keys = sorted(
        coarse_keys,
        key=lambda k: (strict_metric_key(evaluated[k][1]), round(_effective_ensemble_size(evaluated[k][0]), 4)),
        reverse=True,
    )[:3]

    fine_keys_added = []
    for ck in top_coarse_keys:
        base_w = evaluated[ck][0]
        neighbor_opts = []
        for idx, w in enumerate(base_w):
            if w <= 0:
                opts = [0.0, 0.5] if allow_zero_weight else [1.0]
            else:
                opts = sorted({round(max(0.5, w + delta), 2) for delta in (-0.5, 0.0, 0.5)})
            neighbor_opts.append(opts)
        for combo in itertools.product(*neighbor_opts):
            if not is_valid_combo(combo):
                continue
            nk = _normalize_weight_key(combo)
            if nk not in evaluated:
                evaluate(combo)
                fine_keys_added.append(nk)

    final_w, final_sc = coarse_best_w, coarse_best_sc
    if fine_keys_added:
        cand_w, cand_sc = select_robust_best(coarse_keys + fine_keys_added)
        # 미세 소수점 가중치는 coarse 대비 primary 지표가 최소 +0.00005 이상 오를 때만 인정
        if cand_sc[primary] - coarse_best_sc[primary] >= 5e-5:
            final_w, final_sc = cand_w, cand_sc

    # 상위 후보 Top-5 리더보드 요약 구성 (사용자가 과적합 여부를 눈으로 직접 비교 가능)
    ranked_all = sorted(
        evaluated.keys(),
        key=lambda k: (
            round(evaluated[k][1][primary], 6),
            round(evaluated[k][1][secondary], 6),
            round(evaluated[k][1]["ap95"], 6),
            -evaluated[k][1]["below95"],
            round(_effective_ensemble_size(evaluated[k][0]), 4),
            round(evaluated[k][1]["mean_iou"], 6),
        ),
        reverse=True,
    )
    top_candidates = []
    for k in ranked_all[:5]:
        rep_w, sc = evaluated[k]
        top_candidates.append(dict(
            weights=list(rep_w),
            n_eff=round(_effective_ensemble_size(rep_w), 3),
            active_models=sum(1 for w in rep_w if w > 0),
            scores=sc,
        ))

    search_meta = dict(
        ace_alias=ace_alias,
        model_ranking=[models[idx]["alias"] for idx in ranked_idx],
        allow_zero_weight=bool(allow_zero_weight and n >= 3),
        max_weight_ratio=max_weight_ratio,
        selected_n_eff=round(_effective_ensemble_size(final_w), 3),
        selected_active_models=sum(1 for w in final_w if w > 0),
        top_candidates=top_candidates,
    )
    return list(final_w), final_sc, len(evaluated), search_meta


# ── 테스트 이미지 탐색 및 추론 (또는 저장된 submission.csv 로드) ──────────────
def select_device(requested, torch):
    if requested is None or requested == "auto":
        if torch.cuda.is_available():
            return "cuda:0"
        mps = getattr(torch.backends, "mps", None)
        return "mps" if mps is not None and mps.is_available() else "cpu"
    if requested == "cuda" or requested.isdecimal():
        requested = "cuda:" + ("0" if requested == "cuda" else requested)
    if requested.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("현재 Python 환경에서 CUDA를 사용할 수 없습니다.")
    return requested


def find_test_images(test_dir=None, reference_work=None):
    if test_dir is not None:
        root = Path(test_dir).expanduser().resolve()
        candidates = (root / "test_images", root / "sprint_ai_project1_data" / "test_images", root)
        found = next((p for p in candidates if p.is_dir() and any(f.is_file() and f.suffix.lower() == ".png" for f in p.rglob("*"))), None)
        if found is None:
            raise FileNotFoundError(f"테스트 PNG 폴더를 찾지 못했습니다: {root}")
        return found
    bases = [Path.cwd(), Path(__file__).resolve().parent, Path(__file__).resolve().parent.parent]
    if reference_work is not None:
        bases.extend(Path(reference_work).resolve().parents[:4])
    candidates = []
    for base in bases:
        candidates.extend((base / "test_images", base / "sprint_ai_project1_data" / "test_images",
                           base / "ai-16-object-detection" / "sprint_ai_project1_data" / "test_images"))
    candidates.append(Path.home() / ".cache" / "kagglehub" / "competitions" / "ai-16-object-detection"
                      / "sprint_ai_project1_data" / "test_images")
    found = next((p.resolve() for p in candidates if p.is_dir()), None)
    if found is None:
        raise FileNotFoundError("대회 test_images 폴더를 찾지 못했습니다. --test-dir로 직접 지정하세요.")
    return found


def load_test_rows(test_dir):
    from PIL import Image

    rows = []
    for photo in sorted(p for p in test_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".png"):
        if not (photo.stem.isascii() and photo.stem.isdecimal()):
            raise ValueError(f"대회 테스트 파일명은 숫자 image_id여야 합니다: {photo.name}")
        with Image.open(photo) as image:
            width, height = image.size
        rows.append(dict(name=photo.name, path=photo, image_id=int(photo.stem), width=width, height=height))
    if len(rows) != 842:
        raise ValueError(f"이번 대회의 test_images는 842장입니다. 현재 {len(rows)}장을 찾았습니다: {test_dir}")
    if len({r["image_id"] for r in rows}) != len(rows):
        raise ValueError("중복된 image_id 테스트 파일이 있습니다.")
    rows.sort(key=lambda r: r["image_id"])
    return rows


def try_load_cached_test_submission(model_info, test_rows):
    """실행 폴더의 submission.csv + submission_info.json이 best.pt 해시 및 순수 추론(TTA/추가NMS off)과 일치하면 재사용한다."""
    sub_csv = model_info["run_dir"] / "submission.csv"
    sub_info = model_info["run_dir"] / "submission_info.json"
    if not sub_csv.is_file() or not sub_info.is_file():
        return None
    try:
        info = json.loads(sub_info.read_text(encoding="utf-8-sig"))
        if info.get("best_weights_sha256") != model_info["best_sha256"]:
            return None
        if info.get("num_test_images") != len(test_rows):
            return None
        if info.get("post_nms_iou") is not None or info.get("tta_hflip") is True:
            return None
        cfg_unsharp = model_info["config"].get("unsharp_mask") or {}
        info_unsharp = info.get("unsharp_mask") or {}
        if bool(cfg_unsharp.get("enabled")) != bool(info_unsharp.get("enabled")):
            return None
        if cfg_unsharp.get("enabled"):
            if (float(cfg_unsharp.get("radius", 1.5)) != float(info_unsharp.get("radius", 1.5))
                    or int(cfg_unsharp.get("percent", 120)) != int(info_unsharp.get("percent", 120))
                    or int(cfg_unsharp.get("threshold", 3)) != int(info_unsharp.get("threshold", 3))):
                return None
        by_img_id = {r["image_id"]: r for r in test_rows}
        preds = {r["name"]: [] for r in test_rows}
        with sub_csv.open(encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                img_id = int(row["image_id"])
                if img_id not in by_img_id:
                    return None
                img_meta = by_img_id[img_id]
                cid = int(row["category_id"])
                bx, by, bw, bh = float(row["bbox_x"]), float(row["bbox_y"]), float(row["bbox_w"]), float(row["bbox_h"])
                sc = float(row["score"])
                x1, y1, x2, y2 = bx, by, bx + bw, by + bh
                if not (0 < sc <= 1 and 0 <= x1 < x2 <= img_meta["width"] + 1e-3 and 0 <= y1 < y2 <= img_meta["height"] + 1e-3):
                    return None
                x2 = min(x2, float(img_meta["width"]))
                y2 = min(y2, float(img_meta["height"]))
                preds[img_meta["name"]].append(dict(category_id=cid, score=sc, xyxy=[x1, y1, x2, y2]))
        for name in preds:
            preds[name].sort(key=lambda x: -x["score"])
        return preds
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _apply_unsharp_for_test(src, dst, unsharp_cfg):
    from PIL import Image, ImageFilter

    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    filt = ImageFilter.UnsharpMask(
        radius=float(unsharp_cfg.get("radius", 1.5)),
        percent=int(unsharp_cfg.get("percent", 120)),
        threshold=int(unsharp_cfg.get("threshold", 3)),
    )
    with Image.open(src) as img:
        work_img = img.convert("RGB") if img.mode not in ("RGB", "RGBA", "L") else img.copy()
        if work_img.mode == "RGBA":
            r, g, b, a = work_img.split()
            rgb = Image.merge("RGB", (r, g, b)).filter(filt)
            sharpened = Image.merge("RGBA", (*rgb.split(), a))
        else:
            sharpened = work_img.filter(filt)
        save_kwargs = {"compress_level": 1} if dst.suffix.lower() == ".png" else {}
        sharpened.save(dst, **save_kwargs)


def infer_test_with_yolo(model_info, test_rows, work_dir, device_name):
    """저장된 best.pt로 테스트 842장을 원본 설정(Unsharp Masking 포함) 그대로 직접 추론한다."""
    from concurrent.futures import ThreadPoolExecutor
    from tempfile import TemporaryDirectory
    import torch
    from ultralytics import YOLO

    cfg = model_info["config"]
    met = model_info["metrics"]
    imgsz = int(cfg["image_size"])
    batch = int(met.get("train_batch_size") or cfg.get("batch_size", 8))
    max_det = int(cfg.get("max_detections", 100))
    conf = float(cfg.get("conf_threshold", 0.001))
    raw_ids = model_info["raw_ids"]
    unsharp_cfg = cfg.get("unsharp_mask") or {}
    use_unsharp = bool(unsharp_cfg.get("enabled"))

    device = select_device(device_name, torch)
    detector = YOLO(str(model_info["best_pt"]))
    if detector.task != "detect":
        raise ValueError(f"{model_info['alias']}: detect 모델이 아닙니다.")
    pairs = enumerate(detector.names) if isinstance(detector.names, list) else detector.names.items()
    if {int(i): int(v) for i, v in pairs} != raw_ids:
        raise ValueError(f"{model_info['alias']}: 가중치 내부 클래스 번호표 불일치")

    manifest = work_dir / f"test_manifest_{model_info['alias']}.txt"
    preds = {}
    tmp_ctx = TemporaryDirectory(dir=work_dir, prefix=f".unsharp_test_{model_info['alias']}_") if use_unsharp else None
    try:
        if use_unsharp:
            tmp_root = Path(tmp_ctx.name)
            jobs = []
            lookup = {}
            for idx, r in enumerate(test_rows):
                dst = tmp_root / f"{idx:05d}__{r['name']}"
                jobs.append((r["path"].resolve(), dst))
                lookup[dst.resolve()] = r
            workers = min(8, max(2, (os.cpu_count() or 4)))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(lambda job: _apply_unsharp_for_test(job[0], job[1], unsharp_cfg), jobs))
            manifest.write_text("".join(f"{dst}\n" for _, dst in jobs), encoding="utf-8")
        else:
            manifest.write_text("".join(f"{r['path'].resolve()}\n" for r in test_rows), encoding="utf-8")
            lookup = {r["path"].resolve(): r for r in test_rows}

        results = detector.predict(str(manifest), stream=True, imgsz=imgsz, batch=batch,
                                   conf=conf, max_det=max_det, device=device, verbose=False, save=False)
        for result in results:
            row = lookup[Path(result.path).resolve()]
            boxes = result.boxes.cpu()
            items = []
            for cid, score, box in zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist(), strict=True):
                x1, y1, x2, y2 = box
                if 0 < score <= 1 and 0 <= x1 < x2 <= row["width"] and 0 <= y1 < y2 <= row["height"]:
                    items.append(dict(category_id=raw_ids[int(cid)], score=float(score), xyxy=[float(v) for v in box]))
            items.sort(key=lambda x: -x["score"])
            preds[row["name"]] = items
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
        manifest.unlink(missing_ok=True)
        del detector
        gc.collect()
    if set(preds) != {r["name"] for r in test_rows}:
        raise RuntimeError(f"{model_info['alias']}: 일부 테스트 사진 추론 결과가 누락되었습니다.")
    return preds


def write_wbf_submission(destination, test_rows, fused_test_preds, models, weights, audit, val_scores, args, test_dir):
    """WBF 결합 테스트 예측을 대회 8열 submission.csv로 안전하게 저장한다."""
    empty_rows = [r for r in test_rows if not fused_test_preds.get(r["name"])]
    if empty_rows:
        raise ValueError(f"WBF 결합 후 예측이 비어 있는 테스트 사진이 {len(empty_rows)}장 있습니다: {[r['name'] for r in empty_rows[:5]]}")

    csv_rows = []
    for row in test_rows:
        for item in fused_test_preds[row["name"]]:
            x1, y1, x2, y2 = item["xyxy"]
            sc = float(item["score"])
            cid = int(item["category_id"])
            if not (0 < sc <= 1 and 0 <= x1 < x2 <= row["width"] and 0 <= y1 < y2 <= row["height"]):
                raise ValueError(f"테스트 예측 좌표/점수 범위 오류: {row['name']} / {item}")
            csv_rows.append([len(csv_rows) + 1, row["image_id"], cid, *xywh([x1, y1, x2, y2]), sc])

    sub_path = destination / "submission.csv"
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=destination,
                                prefix=".submission-", suffix=".tmp", delete=False) as file:
            temporary = Path(file.name)
            writer = csv.writer(file)
            writer.writerow(["annotation_id", "image_id", "category_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h", "score"])
            writer.writerows(csv_rows)
        temporary.replace(sub_path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)

    save_json(destination / "submission_info.json", dict(
        method="weighted_boxes_fusion",
        dataset_id=audit["dataset_id"],
        split_id=audit["split_id"],
        wbf_settings=dict(
            iou_thr=args.iou_thr,
            score_power=args.score_power,
            skip_box_thr=args.skip_box_thr,
            max_detections=args.max_detections,
            post_nms_iou=args.post_nms_iou,
            weights=weights,
        ),
        validation_scores=val_scores,
        models=[dict(
            alias=m["alias"],
            model_name=m["model_name"],
            weight=w,
            run_dir=str(m["run_dir"]),
            best_weights_path=str(m["best_pt"]),
            best_weights_sha256=m["best_sha256"],
        ) for m, w in zip(models, weights, strict=True)],
        test_dir=str(test_dir),
        num_test_images=len(test_rows),
        num_predictions=len(csv_rows),
    ))
    return sub_path, len(csv_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-dir", type=Path, required=True,
                        help="검증 데이터셋 폴더 (예: ./datasets_v4)")
    parser.add_argument("--split-csv", type=Path, default=None,
                        help="분할표 CSV 직접 지정 (생략 시 dataset-dir 내부 자동 탐색)")
    parser.add_argument("--run", action="append", required=True, metavar="[별칭=]실행폴더[:가중치]",
                        help="앙상블할 완료 실행 폴더. 최소 2개 이상 반복 지정 (예: --run n=runs_combined_v4/yolo26n/...:1.0)")
    parser.add_argument("--weights", type=float, nargs="+", default=None, metavar="W",
                        help="모델별 WBF 가중치 목록 직접 지정 (--run 순서와 동일)")
    parser.add_argument("--search-weights", action="store_true",
                        help="검증셋에서 에이스 모델 기준 + 과적합 방지(유효 모델 수 N_eff 우선) 최적 WBF 가중치 비율 자동 탐색")
    parser.add_argument("--optimize-metric", choices=("map75_95", "map50_95"), default="map75_95",
                        help="--search-weights 최적화 우선 지표 (기본: 팀 공식 기준인 map75_95)")
    parser.add_argument("--no-prune-models", dest="allow_zero_weight", action="store_false", default=True,
                        help="--search-weights에서 약체 모델 자동 제외(가중치 0.0)를 끄고 모든 모델을 최소 1.0 이상 참여시킴")
    parser.add_argument("--max-weight-ratio", type=float, default=6.0, metavar="RATIO",
                        help="--search-weights에서 활성 모델 간 최대/최소 가중치 배율 상한 (기본 6.0, 과적합 방지)")
    parser.add_argument("--iou-thr", type=float, default=0.55, metavar="IOU",
                        help="동일 클래스 상자 병합 IoU 기준 (기본 0.55)")
    parser.add_argument("--score-power", type=float, default=1.0, metavar="P",
                        help="좌표 평균 시 신뢰도 거듭제곱 지수 (기본 1.0)")
    parser.add_argument("--skip-box-thr", type=float, default=0.0, metavar="CONF",
                        help="병합 전 제외할 최소 신뢰도 하한 (기본 0.0=원본 추론 0.001 그대로 유지)")
    parser.add_argument("--max-detections", type=int, default=100, metavar="N",
                        help="사진당 최대 반환 상자 수 (기본 100)")
    post_nms = parser.add_mutually_exclusive_group()
    post_nms.add_argument("--post-nms-iou", type=float, default=None, metavar="IOU",
                          help="선택적 클래스 무관 NMS 기준 (기본 OFF: COCO mAP 특성상 2순위 후보 유지가 Recall 보존에 유리)")
    post_nms.add_argument("--no-post-nms", dest="post_nms_iou", action="store_const", const=None,
                          help="WBF 후 클래스 무관 NMS 비활성화 (기본값)")
    parser.add_argument("--make-submission", action="store_true",
                        help="검증 완료 후 대회 test_images(842장) WBF submission.csv 생성")
    parser.add_argument("--re-infer-test", action="store_true",
                        help="실행 폴더에 검증된 submission.csv가 있어도 best.pt로 테스트 이미지를 다시 GPU 추론")
    parser.add_argument("--test-dir", type=Path, default=None,
                        help="대회 test_images 폴더 경로 (생략 시 자동 탐색)")
    parser.add_argument("--device", default="auto",
                        help="테스트 재추론 시 사용할 장치 (기본 auto)")
    parser.add_argument("--out", type=Path, default=Path("runs_wbf_v4"),
                        help="앙상블 결과 저장 상위 폴더 (기본 ./runs_wbf_v4)")
    args = parser.parse_args()

    if len(args.run) < 2:
        parser.error("WBF 앙상블에는 최소 2개 이상의 --run 실행 폴더가 필요합니다.")
    if not (0.1 <= args.iou_thr <= 0.99):
        parser.error("--iou-thr는 0.1 이상 0.99 이하여야 합니다.")
    if args.score_power <= 0 or not math.isfinite(args.score_power):
        parser.error("--score-power는 0보다 큰 유한한 숫자여야 합니다.")
    if not (0.0 <= args.skip_box_thr < 1.0):
        parser.error("--skip-box-thr는 0 이상 1 미만이어야 합니다.")
    if args.post_nms_iou is not None and not (0.3 <= args.post_nms_iou <= 1.0):
        parser.error("--post-nms-iou는 0.3 이상 1.0 이하여야 합니다 (끄려면 --no-post-nms).")
    if not math.isfinite(args.max_weight_ratio) or args.max_weight_ratio < 1.0:
        parser.error("--max-weight-ratio는 1.0 이상의 유한한 숫자여야 합니다.")

    names, audit, val_rows = inspect_val_bundle(args.dataset_dir, args.split_csv)
    allowed_cats = {int(v) for v in names.values()}
    print(f"검증 데이터 확인 완료 | 사진 {audit['num_val_images']}장 / 정답 객체 {audit['num_val_objects']}개 / "
          f"{audit['num_classes']}종 | split={audit['split_id'][:10]} | dataset={audit['dataset_id'][:10]}", flush=True)

    parsed_specs = [parse_run_spec(raw) for raw in args.run]
    models = []
    seen_aliases = set()
    seen_runs = set()
    for alias, path, w in parsed_specs:
        if path in seen_runs:
            parser.error(f"동일한 실행 폴더가 중복 지정되었습니다: {path}")
        seen_runs.add(path)
        info = load_verified_run(alias, path, w, names, audit, val_rows)
        if info["alias"] in seen_aliases:
            parser.error(f"모델 별칭이 중복됩니다: {info['alias']} (--run 별칭=경로 형식으로 구분하세요)")
        seen_aliases.add(info["alias"])
        models.append(info)

    if args.weights is not None:
        if (len(args.weights) != len(models)
                or any(not math.isfinite(w) or w < 0 for w in args.weights)
                or sum(1 for w in args.weights if w > 0) < 1):
            parser.error(f"--weights 개수는 --run 개수({len(models)}개)와 같고 0 이상(최소 1개는 양수)이어야 합니다.")
        weights = [float(w) for w in args.weights]
    elif any(m["requested_weight"] is not None for m in models):
        weights = [float(m["requested_weight"] if m["requested_weight"] is not None else 1.0) for m in models]
        if sum(1 for w in weights if w > 0) < 1:
            parser.error("모든 모델의 가중치가 0일 수는 없습니다.")
    else:
        weights = [1.0 for _ in models]

    fast_scorer = FastCocoScorer(val_rows, allowed_cats)

    print("\n=== [1단계] 개별 단일 모델 검증 성능 & 서열 (동일 검증셋 326장) ===", flush=True)
    print(f"{'서열':<6} {'별칭':<22} {'모델':<10} {'mAP50':>9} {'mAP50–95':>10} {'mAP75–95':>10} {'AP95':>10} {'IoU<.95실패':>11} {'평균IoU':>10}")
    single_scores = {}
    for m in models:
        sc = score_predictions_coco(val_rows, m["val_predictions"], allowed_cats, scorer=fast_scorer)
        single_scores[m["alias"]] = sc
    ranked_indices = rank_single_models(models, single_scores, args.optimize_metric)
    rank_of_idx = {m_idx: r_pos + 1 for r_pos, m_idx in enumerate(ranked_indices)}
    for idx, m in enumerate(models):
        sc = single_scores[m["alias"]]
        r_pos = rank_of_idx[idx]
        badge = "1위★" if r_pos == 1 else f"{r_pos}위"
        print(f"{badge:<6} {m['alias']:<22} {m['model_name']:<10} {sc['map50']:>9.6f} {sc['map50_95']:>10.6f} "
              f"{sc['map75_95']:>10.6f} {sc['ap95']:>10.6f} {sc['below95']:>10d}개 {sc['mean_iou']:>10.6f}", flush=True)

    best_single_50_95 = max(sc["map50_95"] for sc in single_scores.values())
    best_single_75_95 = max(sc["map75_95"] for sc in single_scores.values())
    best_single_ap95 = max(sc["ap95"] for sc in single_scores.values())
    min_single_below95 = min(sc["below95"] for sc in single_scores.values())

    pred_maps = [m["val_predictions"] for m in models]
    equal_weights = [1.0 for _ in models]
    equal_fused = fuse_dataset_predictions(
        val_rows, pred_maps, equal_weights,
        iou_thr=args.iou_thr, score_power=args.score_power, skip_box_thr=args.skip_box_thr,
        max_det=args.max_detections, post_nms_iou=args.post_nms_iou,
    )
    equal_scores = score_predictions_coco(val_rows, equal_fused, allowed_cats, scorer=fast_scorer)

    searched_count = 0
    search_meta = None
    if args.search_weights:
        weights, final_scores, searched_count, search_meta = search_optimal_weights(
            val_rows, models, allowed_cats, single_scores,
            iou_thr=args.iou_thr, score_power=args.score_power,
            skip_box_thr=args.skip_box_thr, max_det=args.max_detections,
            post_nms_iou=args.post_nms_iou,
            metric_target=args.optimize_metric,
            allow_zero_weight=args.allow_zero_weight,
            max_weight_ratio=args.max_weight_ratio,
            scorer=fast_scorer,
        )
        final_fused = fuse_dataset_predictions(
            val_rows, pred_maps, weights,
            iou_thr=args.iou_thr, score_power=args.score_power, skip_box_thr=args.skip_box_thr,
            max_det=args.max_detections, post_nms_iou=args.post_nms_iou,
        )
    else:
        final_fused = fuse_dataset_predictions(
            val_rows, pred_maps, weights,
            iou_thr=args.iou_thr, score_power=args.score_power, skip_box_thr=args.skip_box_thr,
            max_det=args.max_detections, post_nms_iou=args.post_nms_iou,
        )
        final_scores = score_predictions_coco(val_rows, final_fused, allowed_cats, scorer=fast_scorer)

    print(f"\n=== [2단계] WBF 정밀 앙상블 검증 결과 (클래스 무관 Post-NMS: {args.post_nms_iou if args.post_nms_iou is not None else 'OFF'}) ===", flush=True)
    weight_desc = " : ".join(
        f"{m['alias']}={w:g}" + ("(제외)" if w <= 0 else "")
        for m, w in zip(models, weights, strict=True)
    )
    if args.search_weights:
        print(f"균등 가중치 (1:1...)  | mAP50={equal_scores['map50']:.6f} | mAP50–95={equal_scores['map50_95']:.6f} | "
              f"mAP75–95={equal_scores['map75_95']:.6f} | AP95={equal_scores['ap95']:.6f} | IoU<.95 실패={equal_scores['below95']}개", flush=True)
        print(f"에이스 기준 최적 탐색 ({searched_count}조합 평가 | 에이스={search_meta['ace_alias']} | "
              f"활성 {search_meta['selected_active_models']}/{len(models)}개 | 유효N_eff={search_meta['selected_n_eff']:.2f})", flush=True)
        print(f"선택 가중치           | [{weight_desc}]", flush=True)
        if len(search_meta["top_candidates"]) > 1:
            print("상위 후보 비교 (과적합 점검용 — 동점 시 N_eff 높은 고른 비율 자동 선택):", flush=True)
            for c_i, cand in enumerate(search_meta["top_candidates"], 1):
                cw_str = ":".join(f"{w:g}" for w in cand["weights"])
                csc = cand["scores"]
                mark = "◀선택" if cand["weights"] == weights else ""
                print(f"  #{c_i} [{cw_str:<15}] (활성 {cand['active_models']}개, N_eff={cand['n_eff']:.2f}) | "
                      f"mAP75–95={csc['map75_95']:.6f} | AP95={csc['ap95']:.6f} | 실패={csc['below95']}개 | 평균IoU={csc['mean_iou']:.6f} {mark}", flush=True)
    else:
        print(f"적용 가중치 [{weight_desc}]", flush=True)

    print(f"최종 WBF 점수        | mAP50={final_scores['map50']:.6f} | mAP50–95={final_scores['map50_95']:.6f} | "
          f"mAP75–95={final_scores['map75_95']:.6f} | AP95={final_scores['ap95']:.6f} | "
          f"IoU<.95 실패={final_scores['below95']}개 | 평균IoU={final_scores['mean_iou']:.6f}", flush=True)
    print(f"단일 최고 모델 대비   | ΔmAP50–95 {final_scores['map50_95'] - best_single_50_95:+.6f} | "
          f"ΔmAP75–95 {final_scores['map75_95'] - best_single_75_95:+.6f} | "
          f"ΔAP95 {final_scores['ap95'] - best_single_ap95:+.6f} | "
          f"IoU<.95 실패 {min_single_below95}개 → {final_scores['below95']}개", flush=True)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    tag = "_".join(m["model_name"] for m in models)
    work = args.out.expanduser().resolve() / f"wbf_{len(models)}models_{tag}_{stamp}"
    work.mkdir(parents=True, exist_ok=False)

    # pill_error_analysis.py --predictions 별칭=경로 로 바로 넣을 수 있는 호환 예측 파일 저장
    val_pred_path = work / "validation_predictions.json"
    save_json(val_pred_path, dict(
        schema_version=1,
        model=f"wbf_{len(models)}models",
        split="val",
        dataset_id=audit["dataset_id"],
        split_id=audit["split_id"],
        training_provenance_verified=True,
        raw_conf_threshold=max(float(m["config"].get("conf_threshold", 0.001)) for m in models),
        inference_settings=dict(
            method="weighted_boxes_fusion",
            iou_thr=args.iou_thr,
            score_power=args.score_power,
            skip_box_thr=args.skip_box_thr,
            max_detections=args.max_detections,
            weights={m["alias"]: w for m, w in zip(models, weights, strict=True)},
            post_nms_iou=args.post_nms_iou,
            post_nms_policy="wbf_ensemble" if args.post_nms_iou is None else "wbf_ensemble+class_agnostic_nms",
        ),
        source_models=[dict(
            alias=m["alias"],
            model_name=m["model_name"],
            weight=w,
            run_dir=str(m["run_dir"]),
            best_weights_path=str(m["best_pt"]),
            best_weights_sha256=m["best_sha256"],
        ) for m, w in zip(models, weights, strict=True)],
        predictions=final_fused,
    ))

    save_json(work / "ensemble_summary.json", dict(
        experiment_id=work.name,
        dataset_id=audit["dataset_id"],
        split_id=audit["split_id"],
        num_eval_images=audit["num_val_images"],
        num_eval_objects=audit["num_val_objects"],
        wbf_settings=dict(
            iou_thr=args.iou_thr,
            score_power=args.score_power,
            skip_box_thr=args.skip_box_thr,
            max_detections=args.max_detections,
            post_nms_iou=args.post_nms_iou,
            search_weights=args.search_weights,
            optimize_metric=args.optimize_metric,
            allow_zero_weight=args.allow_zero_weight,
            max_weight_ratio=args.max_weight_ratio,
            searched_combinations=searched_count,
            search_diagnostics=search_meta,
        ),
        weights={m["alias"]: w for m, w in zip(models, weights, strict=True)},
        single_model_scores=single_scores,
        equal_weight_scores=equal_scores,
        final_wbf_scores=final_scores,
        gain_over_best_single=dict(
            map50_95=final_scores["map50_95"] - best_single_50_95,
            map75_95=final_scores["map75_95"] - best_single_75_95,
            ap95=final_scores["ap95"] - best_single_ap95,
            below95_delta=final_scores["below95"] - min_single_below95,
        ),
        validation_predictions_path=str(val_pred_path),
    ))
    print(f"\n검증 예측 및 요약 저장 완료: {work}", flush=True)
    print(f"  - 오류 분석기 연동 명령: .venv/bin/python pill_error_analysis.py --dataset-dir {args.dataset_dir} "
          f"--predictions wbf={val_pred_path} --out ./error_analysis_v4", flush=True)

    if not args.make_submission:
        return

    print("\n=== [3단계] 대회 테스트 842장 WBF 제출 CSV 생성 ===", flush=True)
    test_dir = find_test_images(args.test_dir, models[0]["run_dir"])
    test_rows = load_test_rows(test_dir)
    test_pred_maps = []
    for m, w in zip(models, weights, strict=True):
        if w <= 0:
            print(f"  [{m['alias']}] 가중치 0 (자동 제외됨) -> 테스트 GPU 추론 생략", flush=True)
            test_pred_maps.append({r["name"]: [] for r in test_rows})
            continue
        cached_test = None if args.re_infer_test else try_load_cached_test_submission(m, test_rows)
        if cached_test is not None:
            total_boxes = sum(len(v) for v in cached_test.values())
            print(f"  [{m['alias']}] 검증된 기존 submission.csv 재사용 (SHA256 일치, 예측 {total_boxes}개)", flush=True)
            test_pred_maps.append(cached_test)
        else:
            print(f"  [{m['alias']}] best.pt로 테스트 {len(test_rows)}장 GPU 추론 중...", flush=True)
            inferred = infer_test_with_yolo(m, test_rows, work, args.device)
            total_boxes = sum(len(v) for v in inferred.values())
            print(f"  [{m['alias']}] 테스트 추론 완료 (예측 {total_boxes}개)", flush=True)
            test_pred_maps.append(inferred)

    fused_test = fuse_dataset_predictions(
        test_rows, test_pred_maps, weights,
        iou_thr=args.iou_thr, score_power=args.score_power,
        skip_box_thr=args.skip_box_thr, max_det=args.max_detections,
        post_nms_iou=args.post_nms_iou,
    )
    sub_path, num_rows = write_wbf_submission(work, test_rows, fused_test, models, weights, audit, final_scores, args, test_dir)
    print(f"WBF 제출 CSV 생성 완료! | 사진 {len(test_rows)}장 / 결합 예측 {num_rows}개 | {sub_path}", flush=True)


if __name__ == "__main__":
    main()
