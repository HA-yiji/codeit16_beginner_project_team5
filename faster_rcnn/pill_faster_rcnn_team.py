"""코드잇 AI 16기 알약 객체 검출 · Faster R-CNN MobileNetV3-Large FPN

프로젝트 루트에서 실행한다.
  .venv/bin/python faster-r-cnn/pill_faster_rcnn_team.py --dataset-dir ./datasets --audit-only
  .venv/bin/python faster-r-cnn/pill_faster_rcnn_team.py --dataset-dir ./datasets --image-size original --epochs 50 --batch-size 2 --device cuda:0
  .venv/bin/python faster-r-cnn/pill_faster_rcnn_team.py --image-size 640 --device cuda:0
  .venv/bin/python faster-r-cnn/pill_faster_rcnn_team.py --compare
  .venv/bin/python faster-r-cnn/pill_faster_rcnn_team.py --compare runs_combined
  .venv/bin/python faster-r-cnn/pill_faster_rcnn_team.py --compare runs runs_combined
  .venv/bin/python faster-r-cnn/pill_faster_rcnn_team.py --report
  .venv/bin/python faster-r-cnn/pill_faster_rcnn_team.py --make-submission runs_combined/faster_rcnn/<실행>

--dataset-dir는 images/{train,val}, labels/{train,val}, data.yaml, class_map.json과 분할표가 있는 확장 데이터 폴더다.
생략하면 기존 대회 원본·팀 분할로 학습한다. 두 모드 모두 best_faster_rcnn.pt로 대회 테스트 842장의 submission.csv를 만든다.
테스트 사진은 프로젝트와 KaggleHub 캐시에서 찾으며, 다른 위치라면 --test-dir로 지정한다. 학습 전에 경로와 사진 목록을 검사한다.
--make-submission은 저장된 가중치·설정·classes.json으로 제출 CSV만 다시 만든다. 기존 제출 파일이 있으면 submission_regenerated/<시각>에 저장한다.
최종 검증 예측은 기존 predictions.json/val_image_ids.json과 공통 validation_predictions.json으로 모두 저장한다. 실제 Kaggle 업로드는 --submit을 명시한 학습에서만 한다.
숫자 --image-size는 긴 변을 지정한다. original은 크기를 그대로 유지한다. 양쪽 모두 직사각형 배치 패딩을 사용한다.
매 에포크의 학습 평균 손실과 검증 mAP·Precision·Recall을 저장한다. 최적 가중치는 팀 검증 mAP50–95로 선택한다.
학습률은 기본 ReduceLROnPlateau로 조절한다. mode=max, patience=2, factor=0.5, cooldown=3,
threshold=0.001, threshold_mode=abs, min_lr=0.00001, eps=1e-8이며 초기 학습률은 0.0003이다.
검증 뒤 정한 학습률은 다음 에포크에 적용한다. epoch_metrics.csv의 lr_used/next_lr로 구분한다.
고정 학습률을 사용하려면 --lr-scheduler none을 지정한다. best 저장은 위 스케줄러의 threshold와 무관하게 최고 점수로 결정한다.
epoch_times.csv에 에포크별 학습·검증·추가 진단·전체·누적 시간을 초 단위로 저장한다.
timing.json의 전체 학습 시간은 첫 에포크 시작부터 마지막 에포크 종료까지이며 모델 준비와 종료 후 제출·보고서 작업은 제외한다.
과적합 진단은 첫 회, --train-eval-every의 배수, 마지막 회에 측정한다. 0이면 추가 진단을 생략한다.
--no-eval-loss는 진단 시점에 두 분할의 손실을 추가로 측정하는 절차를 끈다.
학습 후 프로젝트 루트의 overfit_report/<실행이름>__<생성시각>/index.html을 만든다. --report로 다시 만들 때도 새 폴더에 저장한다.
--report runs_combined는 두 모델의 P/R을 저장 형식에 맞게 읽어 공통 표에 표시하고, 각 계산 방식도 표시한다.
비교표는 첫 번째 비교 폴더의 team_comparison/comparison.csv에 저장한다.
"""
import argparse
import base64
import html
import os
import csv
import hashlib
import io
import json
import math
import random
import re
import subprocess
import sys
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile
from collections import Counter, defaultdict
from contextlib import contextmanager, redirect_stdout
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

COMPETITION = "ai-16-object-detection"
MODEL_NAME = "faster_rcnn"
ARCHITECTURE = "fasterrcnn_mobilenet_v3_large_fpn"
WEIGHTS_NAME = "FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT"
FRAMEWORK_PACKAGES = ("torch", "torchvision", "pycocotools")
BEST_RULE = "공통 evaluate의 검증 mAP50–95"
PREPROCESSING = "RGB float32 [0,1], Torchvision detection 기본 정규화, 긴 변을 image_size로 축소·확대"
DEFAULT_EPOCHS, DEFAULT_BATCH, DEFAULT_LR = 15, 2, 0.0003


FIELDS = (
    "run model source epochs_requested batch_requested batch_used image_size seed split epochs_logged "
    "last_logged_epoch curve_peak_epoch curve_peak_map50_95 final_logged_map50_95 peak_minus_final "
    "saved_best_epoch team_map50_95 team_map50 precision recall pr_conf_threshold pr_method loss_pairs chart note "
    "common_category_ids paired_map_epochs paired_loss_epochs train_loss_epochs "
    "train_images train_objects train_classes val_images val_objects val_classes "
    "train_eval_every diagnostic_seconds_total diagnostic_seconds_mean diagnostic_times_logged "
    "timing_status epochs_completed training_total_seconds epoch_seconds_mean epoch_seconds_min "
    "epoch_seconds_max train_seconds_total validation_seconds_total timing_scope legacy_train_time_sec "
    "lr_scheduler initial_lr last_epoch_lr_used final_next_lr best_epoch_lr_used lr_reduction_count lr_reduction_epochs "
    "post_training_diagnostic_seconds_total post_training_diagnostic_times_logged"
).split()
SCORE_KEYS = {
    "precision": "precision", "recall": "recall",
    "map50_95": "map50_95", "map50": "map50",
    "metrics/map50-95(b)": "map50_95", "metrics/map50(b)": "map50",
    "metrics/map50-95": "map50_95", "metrics/map50": "map50",
    "metrics/precision(b)": "precision", "metrics/recall(b)": "recall",
    "metrics/precision": "precision", "metrics/recall": "recall",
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
    pr_curves = [(key, title, color) for key, title, color in
                 (("precision", "Precision", "#764894"), ("recall", "Recall", "#127869"))
                 if any(key in row for row in epochs.values())]
    if pr_curves:
        panels.append(("Validation precision and recall / IoU 0.50", "score (higher is better)", epochs, pr_curves))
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
    if any("lr_used" in row for row in epochs.values()):
        panels.append(("Learning rate / used for this epoch", "learning rate", epochs,
                       [("lr_used", "Used during training", "#764894")]))
    if any("epoch_seconds" in row for row in epochs.values()):
        curves = [("epoch_seconds", "Entire epoch", "#1f2937"),
                  ("train_seconds", "Training", TRAIN_COLOR),
                  ("validation_seconds", "Validation", VAL_COLOR)]
        if any(row.get("diagnostic_seconds", 0) > 0 for row in epochs.values()):
            curves.append(("diagnostic_seconds", "Extra diagnostics", "#764894"))
        panels.append(("Time per epoch / includes validation and saving", "seconds", epochs, curves))
        panels.append(("Elapsed training time / excludes final inference", "seconds", epochs,
                       [("elapsed_training_seconds", "Elapsed", "#127869")]))
    if any("post_training_diagnostic_seconds" in row for row in epochs.values()):
        panels.append(("Post-training diagnostics / saved checkpoints", "seconds (excluded from training time)", epochs,
                       [("post_training_diagnostic_seconds", "Train + validation evaluation", "#7851a9")]))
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
                      drawstyle="steps-post" if key == "lr_used" else "default")
        peak_epoch = record["curve_peak_epoch"]
        if title.startswith("Validation mAP") and peak_epoch in displayed:
            axis.scatter(peak_epoch, record["curve_peak_map50_95"], marker="*", s=100, color="#08765f",
                         edgecolor="white", linewidth=.5, zorder=4, label="peak mAP50-95")
        if title.endswith("full history"):
            axis.set_ylim(-.015, 1.025)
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


def report_precision_recall(metrics, history, is_yolo):
    """모델별 저장 이름을 공통 열로 바꾸되, 선택된 가중치의 P/R만 읽는다."""
    p_key, r_key = (("ultralytics_precision", "ultralytics_recall") if is_yolo else ("precision", "recall"))
    precision, recall = comparison_score(metrics.get(p_key)), comparison_score(metrics.get(r_key))
    threshold = None if is_yolo else comparison_score(metrics.get("pr_conf_threshold"))
    if precision is None or recall is None:
        # 최고 에포크가 확실할 때만 복구한다. 마지막 행으로 바꾸면 다른 가중치의 점수가 된다.
        row = best_epoch_values(history, metrics.get("best_epoch"))
        p_columns = ("metrics/precision(b)", "metrics/precision") if is_yolo else ("precision",)
        r_columns = ("metrics/recall(b)", "metrics/recall") if is_yolo else ("recall",)
        for column in p_columns:
            if precision is None:
                precision = comparison_score(row.get(column))
        for column in r_columns:
            if recall is None:
                recall = comparison_score(row.get(column))
        if not is_yolo and threshold is None:
            threshold = comparison_score(row.get("pr_conf_threshold"))
    method = None
    if precision is not None or recall is not None:
        method = ("Ultralytics box validation, IoU 0.50, smoothed mean F1" if is_yolo
                  else metrics.get("pr_method") or "팀 평가 · 세부 P/R 계산 방식 기록 없음")
    return dict(precision=precision, recall=recall, pr_conf_threshold=threshold, pr_method=method)


def learning_rate_summary(config, metrics):
    """저장된 학습률만 읽는다. 이전 실행의 스케줄러나 마지막 값을 추측하지 않는다."""
    result = dict(lr_scheduler=metrics.get("lr_scheduler") or config.get("lr_scheduler"))
    for key in ("initial_lr", "last_epoch_lr_used", "final_next_lr", "best_epoch_lr_used", "lr_reduction_count"):
        result[key] = number(metrics.get(key))
    if result["initial_lr"] is None:
        result["initial_lr"] = number(config.get("learning_rate"))
    count = result["lr_reduction_count"]
    result["lr_reduction_count"] = int(count) if count is not None and count >= 0 and count.is_integer() else None
    reductions = metrics.get("lr_reduction_epochs")
    result["lr_reduction_epochs"] = ",".join(map(str, reductions)) if isinstance(reductions, list) else None
    return result


def format_learning_rate(value):
    rate = number(value)
    return f"{rate:.8g}" if rate is not None else "기록 없음"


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


def inspect(folder, root, out, run_prefix=None):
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
    if run_prefix:
        run = f"{run_prefix}/{run}" if folder != root else run_prefix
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
    record.update(report_precision_recall(metrics, path, is_yolo))
    record.update(learning_rate_summary(cfg, metrics))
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
    timing, timing_epochs = read_timing(folder, metrics, notes)
    # 이전 실험의 진단 시간은 새 시간 파일이 없다는 이유만으로 지우지 않는다.
    for key, value in timing.items():
        if key != "diagnostic_seconds_total" or value is not None:
            record[key] = value
    record["note"] = " · ".join(notes)
    displayed = {epoch: dict(values) for epoch, values in epochs.items()}
    for epoch, values in timing_epochs.items():
        displayed.setdefault(epoch, {}).update(values)
    displayed = dict(sorted(displayed.items()))
    record["chart"] = draw(record, displayed, losses, out) if displayed else ""
    return record


def show(value):
    if value is None or value == "":
        return "기록 없음"
    if isinstance(value, float):
        return f"{value:.4f}"
    return html.escape(str(value))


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
표의 Precision과 Recall은 선택된 가중치로 검증한 결과입니다. YOLO는 Ultralytics, Faster R-CNN은 팀 평가의 P/R을 표시하며 세부 계산 방식은 실행별 기록에 표시합니다.
두 모델의 P/R 계산 방식은 같지 않습니다. 곡선의 최고·마지막은 에포크별 검증 mAP50–95입니다. 팀 점수는 저장된 metrics.json에서 읽은 로컬 검증 결과입니다.</p>
<div class="scroll"><table><thead><tr><th>실행</th><th>입력 크기</th><th>학습 배치</th><th>기록된 에포크 수</th><th>최고점 에포크</th>
<th>곡선 최고</th><th>곡선 마지막</th><th>팀 mAP50–95</th><th>Precision</th><th>Recall</th><th>학습률 조절</th><th>학습 전체 / 기록 누적</th><th>에포크 평균</th></tr></thead><tbody>"""]
    for idx, row in enumerate(records, start=1):
        page.append(f'<tr><td><a href="#run{idx}">{show(row["model"])} · 실행 {idx}</a></td>')
        for field in ("image_size", "batch_used", "epochs_logged", "curve_peak_epoch", "curve_peak_map50_95",
                      "final_logged_map50_95", "team_map50_95", "precision", "recall"):
            page.append(f"<td>{show(row[field])}</td>")
        page.append(f'<td>{show(row.get("lr_scheduler"))}</td>')
        for field in ("training_total_seconds", "epoch_seconds_mean"):
            page.append(f"<td>{format_duration(row.get(field))}</td>")
        page.append("</tr>")
    page.append("""</tbody></table></div><h2>그래프 읽기</h2>
<p><b>Faster R-CNN의 점수 비교.</b> ‘Common classes / same weights’에서 가로로 같은 위치의 두 점은
같은 에포크가 끝난 모델이 학습 사진 전체(파랑)와 검증 사진 전체(주황)에서 받은 점수입니다.
팀 평가 함수가 양쪽에 정답이 있는 약 종류만 골라 같은 종류를 같은 비중으로 평균 냅니다.
mAP50–95는 상자 위치와 약 종류를 함께 채점한 점수이며 높을수록 좋습니다.
여러 측정 시점에 걸쳐 파란 점은 올라가고 주황 점은 내려가면 과적합을 의심할 수 있습니다.
한 종류의 정답이 몇 개뿐이면 한 건의 성공이나 실패로도 점수가 움직일 수 있습니다.</p>
<p><b>Faster R-CNN의 손실 비교.</b> 손실(loss)은 예측과 정답의 차이를 학습 코드가 계산한 값이며 낮을수록 좋습니다.
‘Training loss / during updates’의 파란 선은 모델이 학습하며 배치마다 계산한 손실의 에포크 평균입니다.
‘Diagnostic loss / same weights’는 에포크가 끝난 가중치를 고정하고 두 사진 묶음에서 따로 측정했을 때 표시합니다.
손실 계산에는 각 사진의 모든 정답 약을 사용합니다. 배치별 총손실에 그 배치의 사진 수를 곱해 더한 뒤 전체 사진 수로 나누므로 마지막 작은 배치도 사진 수에 맞게 반영됩니다.
여기서는 파랑이 계속 내려가는 동안 주황이 올라가는지 보세요. 둘 다 실제로 측정한 에포크에만 비교점을 찍습니다.</p>
<p><b>YOLO 공통 클래스 진단.</b> 별도의 공통 클래스 mAP 그래프는 학습 완료 후 각 에포크의 보존된 체크포인트로 학습·검증 전체를 같은 COCO 기준에서 평가한 값입니다. Ultralytics 에포크 검증 및 best 선택과 별개입니다. 이 추가 추론 시간은 학습 시간에 포함하지 않습니다.</p>
<p><b>YOLO의 손실 비교.</b> box_loss(상자 위치), cls_loss(약 종류) 등 기록된 항목마다 파랑은 학습, 주황은 검증입니다.
학습 때는 사진을 변형해 사용하므로 절대값의 간격 하나보다 같은 기간에 두 값이 움직인 방향을 보세요.</p>
<p><b>검증 점수 읽기.</b> ‘Validation mAP’ 그래프의 두 곡선은 같은 검증 사진에서 상자 겹침 기준을 다르게 적용한 점수입니다.
초록 선은 mAP50–95이며 별은 가장 먼저 기록한 최고점입니다. 전체 기간과 후반 확대를 함께 볼 수 있습니다.
YOLO의 에포크별 점수는 Ultralytics가 계산합니다. 요약 표의 팀 점수는 저장된 모델을 팀 코드로 채점한 값입니다.</p>
<p><b>학습률 읽기.</b> ‘Learning rate / used for this epoch’는 해당 에포크의 가중치 갱신에 실제 사용한 학습률입니다.
검증 후 결정한 next_lr는 다음 에포크부터 사용합니다. 마지막 에포크의 next_lr는 이후 학습을 실행했다는 뜻이 아닙니다.
학습률 이력이 없는 과거 실행에는 이 그래프를 만들지 않습니다.</p><h2>실행별 기록</h2>""")
    for idx, row in enumerate(records, start=1):
        page.append(f'<article id="run{idx}"><h3>{show(row["model"])} · 실행 {idx}</h3>'
                    f'<p class="path">{show(row["run"])}</p>'
                    f'<p>에포크 점수 출처 {show(row["source"])} · 기록 마지막 에포크 {show(row["last_logged_epoch"])}'
                    f' · 저장된 최고 가중치의 에포크 {show(row["saved_best_epoch"])}</p>'
                    f'<p>설정 에포크 {show(row["epochs_requested"])} · 요청 배치 {show(row["batch_requested"])}'
                    f' · 실제 학습 배치 {show(row["batch_used"])} · seed {show(row["seed"])}'
                    f' · 분할 식별값 {show(row["split"])}</p>'
                    f'<p>팀 mAP50–95 {show(row["team_map50_95"])} · 팀 mAP50 {show(row["team_map50"])}</p>'
                    f'<p>Precision {show(row["precision"])} · Recall {show(row["recall"])}'
                    f' · P/R 계산 방식 {show(row.get("pr_method"))}</p>')
        if row.get("lr_scheduler") is not None or row.get("initial_lr") is not None:
            page.append(f'<p>학습률 조절 {show(row.get("lr_scheduler"))}'
                        f' · 초기 {format_learning_rate(row.get("initial_lr"))}'
                        f' · 마지막 학습에 사용 {format_learning_rate(row.get("last_epoch_lr_used"))}'
                        f' · 마지막 검증 후 설정 {format_learning_rate(row.get("final_next_lr"))}</p>'
                        f'<p>최고 가중치를 학습한 학습률 {format_learning_rate(row.get("best_epoch_lr_used"))}'
                        f' · 실제 감소 횟수 {show(row.get("lr_reduction_count"))}'
                        f' · 감소한 에포크 {"없음" if row.get("lr_reduction_count") == 0 else show(row.get("lr_reduction_epochs"))}</p>')
        if row.get("training_total_seconds") is not None:
            time_label = "학습 전체 시간" if row.get("timing_status") == "completed" else "마지막 완료 에포크까지 기록된 누적 시간"
            page.append(f'<p><b>{time_label} {format_duration(row["training_total_seconds"])}</b>'
                        f' · 시간 기록 {show(row.get("epochs_completed"))}에포크'
                        f' · 에포크 평균 {format_duration(row.get("epoch_seconds_mean"))}'
                        f' · 최단 {format_duration(row.get("epoch_seconds_min"))}'
                        f' · 최장 {format_duration(row.get("epoch_seconds_max"))}</p>')
            page.append(f'<p>단계별 합계 — 학습 {format_duration(row.get("train_seconds_total"))}'
                        f' · 검증 {format_duration(row.get("validation_seconds_total"))}'
                        f' · 추가 진단 {format_duration(row.get("diagnostic_seconds_total"))}</p>')
            page.append(f'<p>{show(row.get("timing_scope"))}</p>'
                        '<p>시간 표시는 시:분:초이며 CSV에는 초 단위 수치를 저장합니다. '
                        '에포크 평균은 각 에포크 소요 시간의 평균입니다. 전체 시간에는 에포크 사이의 처리도 포함됩니다.</p>')
        elif row.get("legacy_train_time_sec") is not None:
            page.append(f'<p>이전 코드의 전체 시간 기록 {format_duration(row["legacy_train_time_sec"])} '
                        '(train_time_sec). 에포크별 시간은 기록되지 않았습니다. '
                        '이 값은 이전 코드의 측정 범위이므로 새 전체 시간과 구분합니다.</p>')
        else:
            page.append('<p>학습 시간 기록 없음.</p>')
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


def zip_report_dir(folder):
    """생성된 보고서 폴더를 같은 위치에 .zip 파일로 원자적으로 압축한다."""
    folder = Path(folder).resolve()
    archive = folder.with_name(folder.name + ".zip")
    with tempfile.NamedTemporaryFile(dir=folder.parent, prefix=".report-", suffix=".zip", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        with ZipFile(tmp_path, "w", compression=ZIP_DEFLATED) as zf:
            for item in sorted(folder.rglob("*")):
                if item.is_file():
                    zf.write(item, arcname=item.relative_to(folder.parent).as_posix())
        os.replace(tmp_path, archive)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise
    return archive


def generate_report(roots, out):
    """단일 실행 또는 하나 이상의 runs 폴더 기록을 읽고 오프라인 HTML과 ZIP을 생성한다."""
    if isinstance(roots, (str, Path)):
        root_list = [Path(roots).expanduser().resolve()]
    else:
        root_list = [Path(r).expanduser().resolve() for r in roots]
    if not root_list:
        raise ValueError("보고서를 생성할 실행 폴더를 하나 이상 지정하세요.")
    out = Path(out).resolve()
    unique_roots = []
    seen_roots = set()
    for root in root_list:
        if not root.is_dir():
            raise ValueError(f"실행 폴더를 찾지 못했습니다. 경로를 확인하세요. {root}")
        if root == out:
            raise ValueError("보고서 저장 폴더(--out)는 실행 폴더(--runs)와 다른 경로를 사용하세요.")
        if root not in seen_roots:
            seen_roots.add(root)
            unique_roots.append(root)
    out.mkdir(parents=True, exist_ok=True)
    multi = len(unique_roots) > 1
    records = []
    seen_folders = set()
    for root in unique_roots:
        prefix = root.name if multi else None
        for folder in discover(root):
            resolved = folder.resolve()
            if resolved in seen_folders:
                continue
            seen_folders.add(resolved)
            row = inspect(folder, root, out, run_prefix=prefix)
            if row is not None:
                records.append(row)
    if not records:
        joined = ", ".join(str(r) for r in unique_roots)
        raise ValueError(f"실행 기록을 찾지 못했습니다. --report로 지정한 폴더를 확인하세요. {joined}")
    with (out / "summary.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(records)
    write_html(records, out)
    archive = zip_report_dir(out)
    print(f"확인한 실행 {len(records)}개 / 그래프가 있는 실행 {sum(bool(r['chart']) for r in records)}개")
    print(f"과적합 점검 ZIP {archive}", flush=True)
    return out / "index.html"


def project_root():
    """faster-r-cnn 아래에 실행 파일을 두면 그 상위가 프로젝트 루트다."""
    here = Path(__file__).resolve().parent
    return here.parent if here.name == "faster-r-cnn" else here


def create_overfit_report(sources):
    """보고서는 실행 폴더 밖의 공통 폴더에 매번 새로 만든다. 여러 폴더 통합도 지원한다."""
    if isinstance(sources, (str, Path)):
        source_list = [Path(sources).expanduser().resolve()]
    else:
        source_list = [Path(s).expanduser().resolve() for s in sources]
    if not source_list:
        raise ValueError("실행 기록 폴더를 하나 이상 지정하세요.")
    for source in source_list:
        if not source.is_dir():
            raise ValueError(f"실행 기록 폴더가 없습니다: {source}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    name_prefix = "__".join(dict.fromkeys(s.name for s in source_list))
    out = project_root() / "overfit_report" / f"{name_prefix}__{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    return generate_report(source_list, out)


def write_overfit_report(work):
    try:
        path = create_overfit_report(work)
    except (OSError, RuntimeError, ValueError, ImportError) as error:
        print(f"보고서 생성 실패 ({error}). 에포크별 수치는 {work / 'epoch_metrics.csv'}에 있습니다.", file=sys.stderr)
    else:
        print(f"과적합 점검 그래프 {path}", flush=True)


def main(argv=None, runner=None, make_row=None):
    args = arguments(argv)
    if args.compare is not None:
        show_comparison(args.compare)
        return
    if args.report is not None:
        sources = args.report if args.report else [args.out or Path("runs_combined/faster_rcnn")]
        print(f"과적합 점검 그래프 {create_overfit_report(sources)}", flush=True)
        return
    if args.make_submission is not None:
        make_submission(args.make_submission, args.test_dir, args.device)
        return
    runner = runner or run_model
    if args.check_split and args.dataset_dir:
        split_csv, rows = read_combined_split(args.dataset_dir, args.split_csv_path)
        counts = Counter(split for split, _, _ in rows.values())
        print(f"확장 분할표 {split_csv} | 학습 {counts['train']}장 / 검증 {counts['val']}장")
        return
    if args.check_split:
        photos = image_rows(find_data_dir(args.data_dir) / "train_images")
        splits, excluded = load_dataset_split(args.split_csv_path, photos)
        print(f"학습 {len(splits['train'])}장 / 검증 {len(splits['val'])}장 / 제외 {excluded}")
        return

    # 1. CSV로 사진을 나누고 한 사진의 정답들을 모은다.
    audit = None
    if args.dataset_dir:
        names, audit, rows = inspect_bundle(args.dataset_dir, args.split_csv_path)
        train_rows, val_rows, test_rows = rows["train"], rows["val"], []
        raw_ids = [int(names[i]) for i in range(len(names))]
        if len(set(raw_ids)) != len(raw_ids):
            raise ValueError("원본 알약 종류 번호가 정수로 변환한 뒤 겹칩니다.")
        args.split_csv_path = Path(audit["split_csv_path"])
        args.split_id, args.dataset_id = audit["split_id"], audit["dataset_id"]
        for split, part in audit["splits"].items():
            print(f"{split} | 사진 {part['images']}장 / 정답 {part['objects']}개 / "
                  f"등장 {part['classes']}종 / 가로×세로 {part['sizes']}", flush=True)
        print(f"확장 데이터 번호표 {len(raw_ids)}종 / 분할 {args.split_id[:12]} / 데이터 {args.dataset_id[:12]}")
        if any(not part["objects"] for part in audit["splits"].values()):
            raise ValueError("학습과 검증 양쪽에 정답 객체가 있어야 합니다.")
    else:
        train_rows, val_rows, test_rows, raw_ids = prepare_dataset(args)
    if not args.dataset_dir and len(test_rows) != 842:
        raise ValueError(f"대회 테스트 PNG는 842장입니다. 현재 {len(test_rows)}장입니다. 원본 test_images 경로를 확인하세요.")
    args.image_size_mode = "original" if args.image_size == "original" else "long_edge"
    if args.image_size_mode == "original":
        sizes = sorted({(row["width"], row["height"]) for row in train_rows + val_rows})
        args.original_sizes_wh = [list(size) for size in sizes]
        long_edges = {max(size) for size in sizes}
        if len(long_edges) == 1:
            args.image_size = next(iter(long_edges))
        print(f"원본 크기 유지 | 학습·검증 원본 가로×세로 {sizes}", flush=True)
    if args.audit_only:
        print("팀 분할과 사진별 정답 검사 완료")
        return
    if args.dataset_dir:
        # 긴 학습을 시작하기 전에 제출 대상까지 확인해 CSV 생성을 조용히 생략하지 않는다.
        test_rows = find_test_rows(args.test_dir)
    else:
        validate_test_rows(test_rows)
    args.test_dir = Path(os.path.commonpath([str(row["path"].resolve().parent) for row in test_rows]))
    print(f"제출 대상 테스트 사진 {len(test_rows)}장 확인", flush=True)
    experiment_id = MODEL_NAME + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    work = (args.out / experiment_id).resolve()
    work.mkdir(parents=True)
    # 2. 학습한 모델의 최적 가중치로 검증 사진과 테스트 사진의 알약을 찾는다.
    import numpy as np
    import torch
    device = args.device
    if device in (None, "auto"):
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device == "cuda" or device.isdecimal():
        device = "cuda:" + ("0" if device == "cuda" else device)
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise SystemExit("현재 파이썬 환경이 CUDA를 인식하지 못합니다.")
    if device == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("현재 파이썬 환경에서 mps 장치를 사용할 수 없습니다.")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    # 두 모델 모두 같은 사진 이름과 정렬 규칙으로 분할을 식별한다.
    if audit is not None:
        save_json(work / "dataset_audit.json", audit)
    else:
        split_names = {split: sorted(row["name"] for row in rows)
                       for split, rows in (("train", train_rows), ("val", val_rows))}
        args.split_id = hashlib.sha256(json.dumps(split_names, ensure_ascii=False).encode("utf-8")).hexdigest()
    print(f"모델 {ARCHITECTURE} / 장치 {device} / 분할 {args.split_id[:8]} / 결과 폴더 {work}", flush=True)
    train_classes = sorted({cid for row in train_rows for cid in row["labels"]})
    val_classes = sorted({cid for row in val_rows for cid in row["labels"]})
    args.common_class_ids = sorted(set(train_classes).intersection(val_classes))  # 팀 번호 0부터 시작
    args.common_category_ids = [raw_ids[cid] for cid in args.common_class_ids]  # 같은 순서의 대회 원본 번호
    args.diagnostic_split_counts = {
        key: {"images": len(rows), "objects": sum(len(row["labels"]) for row in rows), "classes": len(ids)}
        for key, rows, ids in (("train", train_rows, train_classes), ("val", val_rows, val_classes))
    }
    args.num_classes = len(raw_ids)
    save_config(work, args, experiment_id, device)
    # 중간에 멈추더라도 best 가중치로 제출 파일을 복구할 수 있게 번호표부터 보존한다.
    save_json(work / "classes.json", [dict(class_id=i, category_id=cid) for i, cid in enumerate(raw_ids)])
    val_predictions, test_predictions, stats = runner(args, train_rows, val_rows, test_rows, raw_ids, work, device)

    # 3. 해당 실행에 사용한 검증 사진만 채점한다. predictions.json의 약 번호는 팀 class_id다.
    scores = evaluate(val_rows, val_predictions, include_pr=True, num_classes=len(raw_ids))
    image_ids = validation_ids(val_rows)
    save_json(work / "val_image_ids.json", image_ids)
    save_json(work / "predictions.json", convert_predictions(val_rows, val_predictions, image_ids, num_classes=len(raw_ids)))
    metrics = dict(experiment_id=experiment_id, **scores, **stats, official_score=None,
                   num_eval_images=len(val_rows), num_inferred_images=len(val_predictions),
                   num_test_images=len(test_predictions), num_val_classes=len(val_classes), num_classes=len(raw_ids),
                   pr_method="COCO IoU 0.50, macro at max mean per-class F1 (observed scores)",
                   pr_iou=0.50, ap_per_class=None, peak_gpu_memory_mb=None,
                   model_size_mb=Path(stats["best_weights_path"]).stat().st_size / 2**20)
    try:
        cache_path = save_validation_predictions(work, val_predictions, raw_ids,
                                                 json.loads((work / "config.json").read_text(encoding="utf-8")), device, stats)
        metrics["validation_predictions_path"] = str(cache_path)
    except (OSError, ValueError, KeyError, TypeError) as error:
        metrics["validation_predictions_path"] = None
        print(f"공통 검증 예측 JSON 저장 실패 (기존 predictions.json과 평가 결과 유지): {error}", file=sys.stderr, flush=True)
    save_json(work / "metrics.json", metrics)
    print(f"검증 mAP50={scores['map50']:.4f}, mAP50–95={scores['map50_95']:.4f}, mAP75–95={scores['map75_95']:.4f}, "
          f"Precision={scores['precision']:.4f}, Recall={scores['recall']:.4f}")

    # 4. 테스트 예측을 대회 CSV로 저장한다. --submit이면 이 파일을 한 번 제출한다.
    path = work / "submission.csv"
    try:
        write_submission(path, test_rows, test_predictions, raw_ids, make_row or submission_row)
        save_submission_info(work, test_rows, raw_ids, weights_path=Path(stats["best_weights_path"]),
                             config=json.loads((work / "config.json").read_text(encoding="utf-8")),
                             device=device, best_epoch=stats.get("best_epoch"))
    finally:
        write_overfit_report(work)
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


def validate_test_rows(rows):
    """대회 테스트 사진 842장과 숫자 image_id의 유일성을 추론 전에 확인한다."""
    if len(rows) != 842:
        raise ValueError(f"대회 테스트 PNG는 842장이어야 합니다. 현재 {len(rows)}장입니다.")
    stems = [Path(row["name"]).stem for row in rows]
    if any(not stem.isascii() or not stem.isdecimal() for stem in stems):
        raise ValueError("테스트 사진 파일명에는 숫자 image_id가 필요합니다.")
    if len({row["name"] for row in rows}) != len(rows) or len({int(stem) for stem in stems}) != len(rows):
        raise ValueError("테스트 사진 파일명 또는 숫자 image_id가 중복됩니다.")
    return rows


def find_test_rows(test_dir=None):
    """대회 test_images를 찾는다. 직접 지정한 경로가 틀리면 다른 데이터로 우회하지 않는다."""
    if test_dir is not None:
        base = Path(test_dir).expanduser().resolve()
        if not base.is_dir():
            raise FileNotFoundError(f"테스트 사진 폴더가 없습니다: {base}")
        candidates = [base / "test_images", base / "sprint_ai_project1_data" / "test_images",
                      base / COMPETITION / "sprint_ai_project1_data" / "test_images", base]
    else:
        candidates = []
        for base in (Path.cwd(), project_root(), Path(__file__).resolve().parent):
            candidates.extend((base / "test_images", base / "sprint_ai_project1_data" / "test_images",
                               base / COMPETITION / "sprint_ai_project1_data" / "test_images"))
        candidates.append(Path.home() / ".cache" / "kagglehub" / "competitions" / COMPETITION
                          / "sprint_ai_project1_data" / "test_images")
    seen = set()
    for folder in candidates:
        folder = folder.resolve()
        if folder in seen or not folder.is_dir():
            continue
        seen.add(folder)
        try:
            rows = list(image_rows(folder).values())
        except FileNotFoundError:
            continue
        validate_test_rows(rows)
        print(f"대회 테스트 사진 {len(rows)}장 | {folder}", flush=True)
        return rows
    requested = f"지정한 경로 {Path(test_dir).expanduser()}에서" if test_dir is not None else "프로젝트와 KaggleHub 캐시에서"
    raise FileNotFoundError(f"{requested} 대회 test_images를 찾지 못했습니다. --test-dir로 테스트 사진 폴더를 지정하세요.")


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


def submission_destination(work):
    """기존 CSV 및 제출 근거는 보존하고 재생성 결과는 별도 폴더로 보낸다."""
    work = Path(work)
    if not any((work / name).exists() for name in ("submission.csv", "submission_info.json", "kaggle_submission.log")):
        return work
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    dest = work / "submission_regenerated" / stamp
    dest.mkdir(parents=True, exist_ok=False)
    return dest


def save_validation_predictions(work, predictions, raw_ids, config, device, stats):
    """공통 오류 분석 형식. 기존 COCO predictions.json과 val_image_ids.json도 유지한다."""
    best = Path(stats["best_weights_path"])
    with best.open("rb") as file:
        weight_hash = hashlib.file_digest(file, "sha256").hexdigest()
    path = work / "validation_predictions.json"
    verified = bool(config.get("dataset_id") and config.get("split_id"))
    save_json(path, dict(schema_version=1, model=MODEL_NAME, split="val",
                         dataset_id=config.get("dataset_id"), split_id=config.get("split_id"),
                         training_provenance_verified=verified, raw_conf_threshold=config["conf_threshold"],
                         inference_settings=dict(image_size=config["image_size"], image_size_mode=config["image_size_mode"],
                                                 batch_size=stats.get("train_batch_size",config["batch_size"]),
                                                 max_detections=config["max_detections"], conf_threshold=config["conf_threshold"],
                                                 post_nms_iou=None, post_nms_policy="native_only", device=device),
                         best_weights_path=str(best.resolve()), best_weights_sha256=weight_hash,
                         predictions={name:[dict(category_id=int(raw_ids[cid]), score=float(score), xyxy=list(map(float,box)))
                                            for cid,score,box in objects] for name,objects in predictions.items()}))
    return path


def save_submission_info(work, test_rows, raw_ids, *, weights_path, config, device, best_epoch=None, destination=None):
    """이 CSV가 어떤 실행·가중치·크기·약 번호표에서 나왔는지 함께 남긴다."""
    work, weights_path = Path(work), Path(weights_path)
    destination = Path(destination) if destination is not None else work
    with weights_path.open("rb") as file:
        weight_hash = hashlib.file_digest(file, "sha256").hexdigest()
    with (destination / "submission.csv").open(encoding="utf-8", newline="") as file:
        prediction_count = sum(1 for _ in csv.DictReader(file))
    info = dict(
        created_at_utc=datetime.now(timezone.utc).isoformat(),
        source_run=str(work.resolve()), dataset_id=config.get("dataset_id"), split_id=config.get("split_id"),
        weights_path=str(weights_path.resolve()), weights_sha256=weight_hash,
        best_epoch=best_epoch, architecture=config.get("architecture", ARCHITECTURE),
        config_path=str((work / "config.json").resolve()),
        classes_path=str((work / "classes.json").resolve()),
        image_size=config.get("image_size"), image_size_mode=config.get("image_size_mode", "long_edge"),
        batch_size=config.get("batch_size", DEFAULT_BATCH), device=str(device),
        conf_threshold=config.get("conf_threshold", 0.001), max_detections=config.get("max_detections", 100),
        num_test_images=len(test_rows), num_predictions=prediction_count,
        test_directory=os.path.commonpath([str(Path(row["path"]).resolve().parent) for row in test_rows]),
        num_classes=len(raw_ids), raw_category_ids=list(raw_ids),
    )
    save_json(destination / "submission_info.json", info)


def make_submission(run_dir, test_dir=None, device=None):
    """완료된 실행의 최고 가중치와 저장 설정만으로 제출 CSV를 다시 만든다."""
    work = Path(run_dir).expanduser().resolve()
    weights_path = work / "best_faster_rcnn.pt"
    for path in (work / "config.json", work / "classes.json", weights_path):
        if not path.is_file():
            raise FileNotFoundError(f"제출 생성에 필요한 실행 파일이 없습니다: {path}")
    config = json.loads((work / "config.json").read_text(encoding="utf-8-sig"))
    classes = json.loads((work / "classes.json").read_text(encoding="utf-8-sig"))
    metrics_path = work / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8-sig")) if metrics_path.is_file() else {}
    if not isinstance(config, dict) or not isinstance(metrics, dict):
        raise ValueError("config.json과 metrics.json은 JSON 객체여야 합니다.")
    if config.get("architecture", ARCHITECTURE) != ARCHITECTURE:
        raise ValueError(f"이 제출 생성기는 {ARCHITECTURE} 가중치를 사용합니다.")
    if not isinstance(classes, list) or not classes:
        raise ValueError("classes.json에 학습 때 저장한 약 번호표가 필요합니다.")
    if any(not isinstance(row, dict) or type(row.get("class_id")) is not int
           or type(row.get("category_id")) is not int or row["category_id"] <= 0 for row in classes):
        raise ValueError("classes.json의 class_id와 category_id는 유효한 정수여야 합니다.")
    classes = sorted(classes, key=lambda row: row["class_id"])
    raw_ids = [row["category_id"] for row in classes]
    if [row["class_id"] for row in classes] != list(range(len(classes))) or len(set(raw_ids)) != len(raw_ids):
        raise ValueError("약 번호표는 0부터 연속된 class_id와 서로 다른 원본 category_id가 필요합니다.")
    if any(record.get("num_classes") is not None and record["num_classes"] != len(raw_ids)
           for record in (config, metrics)):
        raise ValueError("저장된 약 종류 수가 classes.json과 다릅니다.")

    def integer(value, name, minimum=1):
        if type(value) is not int or value < minimum:
            raise ValueError(f"저장된 {name} 값이 유효하지 않습니다: {value!r}")
        return value

    size = config.get("image_size")
    original = config.get("image_size_mode") == "original" or size == "original"
    resize_limit = integer(size, "image_size") if not original or type(size) is int else 640
    batch = metrics.get("train_batch_size")
    batch = config.get("batch_size", DEFAULT_BATCH) if batch is None else batch
    confidence = config.get("conf_threshold", 0.001)
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not math.isfinite(confidence) or not 0 <= confidence < 1:
        raise ValueError("저장된 conf_threshold는 0 이상 1 미만이어야 합니다.")
    settings = dict(image_size=size, image_size_mode="original" if original else "long_edge",
                    resize_limit=resize_limit, batch_size=integer(batch, "batch_size"),
                    num_workers=integer(config.get("num_workers", 2), "num_workers", 0),
                    conf_threshold=float(confidence),
                    max_detections=integer(config.get("max_detections", 100), "max_detections"))
    test_rows = find_test_rows(test_dir if test_dir is not None else config.get("test_dir"))
    import torch
    from torch.utils.data import DataLoader
    selected = str(device or "auto")
    if selected == "auto":
        selected = "cuda:0" if torch.cuda.is_available() else "cpu"
    if selected == "cuda" or selected.isdecimal():
        selected = "cuda:" + ("0" if selected == "cuda" else selected)
    if selected.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("현재 파이썬 환경이 CUDA를 인식하지 못합니다.")
    if selected == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("현재 파이썬 환경에서 MPS를 사용할 수 없습니다.")
    model = load_submission_model(settings, len(raw_ids), weights_path).to(selected)

    def loader(rows):
        return DataLoader(PillDataset(rows), batch_size=settings["batch_size"], shuffle=False,
                          collate_fn=detection_batch, num_workers=settings["num_workers"])

    print(f"저장된 최고 가중치로 제출 추론 | 크기 {size} / 모드 {settings['image_size_mode']} / "
          f"배치 {settings['batch_size']} / 장치 {selected}", flush=True)
    predictions = predict(model, loader(test_rows), selected)
    missing = [row for row in test_rows if not predictions.get(row["name"])]
    if missing:
        model.roi_heads.score_thresh = 0.0
        for name, objects in predict(model, loader(missing), selected).items():
            if objects:
                predictions[name] = [max(objects, key=lambda obj: obj[1])]
    # write_submission이 사진 누락·원본 좌표·약 번호를 검사한 뒤 파일을 교체한다.
    destination = submission_destination(work)
    path = destination / "submission.csv"
    write_submission(path, test_rows, predictions, raw_ids)
    save_submission_info(work, test_rows, raw_ids, weights_path=weights_path,
                         config={**config, **settings}, device=selected, best_epoch=metrics.get("best_epoch"), destination=destination)
    return path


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


def prepare_dataset(args):
    root = find_data_dir(args.data_dir)
    args.data_dir = root  # 원본을 자동으로 내려받아도 실습에서 같은 사진을 다시 찾을 수 있다.
    photos = image_rows(root / "train_images")
    splits, excluded = load_dataset_split(args.split_csv_path, photos)
    aliases = load_annotations(root / "train_annotations", photos, excluded)
    raw_ids = load_class_mapping(args.class_mapping_path, args.data_yaml_path, aliases)
    class_to_id = {raw_id: class_id for class_id, raw_id in enumerate(raw_ids)}
    train_rows, val_rows = splits["train"], splits["val"]
    for row in train_rows + val_rows:
        if not row["labels"]:
            raise ValueError(f"팀 학습·검증 사진에 연결된 정답이 없습니다: {row['name']}")
        row["labels"] = [class_to_id[raw_id] for raw_id in row["labels"]]
    if len({cid for row in val_rows for cid in row["labels"]}) != 30:
        raise ValueError("팀 검증 사진 47장에 등장하는 약 종류 수(30종)가 다릅니다.")
    test_rows = find_test_rows(args.test_dir or root / "test_images")
    print(f"학습 {len(train_rows)}장 / 검증 {len(val_rows)}장(30종) / 제외 {len(excluded)}장 / 테스트 {len(test_rows)}장")
    return train_rows, val_rows, test_rows, raw_ids


def faster_target(bboxes, class_ids):
    return {"boxes": bboxes, "labels": [class_id + 1 for class_id in class_ids]}


def total_loss(losses):
    return sum(losses.values())


def update_weights(loss, optimizer):
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


def decode_output(boxes, labels, scores):
    return [(label - 1, score, box) for box, label, score in zip(boxes, labels, scores, strict=True)]


class PillDataset:
    """사진 한 장 → RGB 텐서 + 그 사진의 모든 정답 + 파일명."""
    def __init__(self, rows, target=faster_target):
        self.rows = rows
        self.target = target

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        import torch
        from PIL import Image
        from torchvision.transforms.functional import to_tensor

        row = self.rows[index]
        with Image.open(row["path"]) as photo:
            image = to_tensor(photo.convert("RGB"))
        labels = self.target(row["boxes"], row["labels"])
        targets = {"boxes": torch.tensor(labels["boxes"], dtype=torch.float32).reshape(-1, 4),
                   "labels": torch.tensor(labels["labels"], dtype=torch.int64)}
        return image, targets, row["name"]  # 모델 안에서만 배경이 0, 알약은 1부터 시작


def detection_batch(samples):
    return tuple(zip(*samples))  # 사진마다 상자 수가 달라 각 사진의 정답을 따로 둔다.


def predict(model, loader, device, decode=decode_output):
    import torch

    model.eval()
    predictions = {}
    with torch.inference_mode():
        for images, _, names in loader:
            outputs = model([image.to(device) for image in images])
            for name, output in zip(names, outputs, strict=True):
                predictions[name] = decode(output["boxes"].tolist(), output["labels"].tolist(), output["scores"].tolist())
    return predictions


@contextmanager
def diagnostic_random_state(device, seed):
    """추가 추론의 로더와 손실의 상자 샘플링이 다음 학습의 난수열을 소비하지 않게 한다."""
    import torch

    device = torch.device(device)
    # CPU 상태는 fork_rng가 항상 보존한다. GPU는 실제 사용하는 장치만 보존한다.
    devices = [] if device.type == "cpu" else [device]
    with torch.random.fork_rng(devices=devices, device_type=device.type):
        torch.default_generator.manual_seed(seed)
        if device.type == "cuda":
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
        elif device.type == "mps":
            torch.mps.manual_seed(seed)
        yield


def diagnostic_losses(model, loaders, device, loss_fn):
    """같은 가중치·고정된 사진 순서로 두 분할의 총손실을 측정한다. 가중치·정규화 통계는 고정한다."""
    import torch

    modes = [(module, module.training) for module in model.modules()]
    result = {}
    try:
        model.eval()
        # torchvision Faster R-CNN에서 이 세 객체의 플래그가 손실 반환/계산을 선택한다.
        # 하위 모듈까지 train()으로 전환하면 정규화 통계 등이 달라질 수 있다.
        model.training = model.rpn.training = model.roi_heads.training = True
        with torch.no_grad():
            for name, loader in loaders:
                weighted_loss = 0.0
                image_count = 0
                for images, targets, _ in loader:
                    images = [image.to(device) for image in images]
                    targets = [{key: value.to(device) for key, value in target.items()} for target in targets]
                    loss = loss_fn(model(images, targets)).item()
                    if not math.isfinite(loss):
                        raise ValueError(f"{name} 진단 손실이 유한하지 않습니다.")
                    weighted_loss += loss * len(images)
                    image_count += len(images)
                result[name] = weighted_loss / image_count
    finally:
        for module, previous in modes:
            module.training = previous
    return result


def parse_image_size(value):
    if value.lower() == "original":
        return "original"
    try:
        size = int(value)
    except ValueError:
        size = 0
    if size <= 0:
        raise argparse.ArgumentTypeError("긴 변의 양의 픽셀 수 또는 original을 입력하세요.")
    return size


def keep_original_size(transform):
    """학습과 추론 모두 사진과 상자 좌표를 원본 크기로 유지하고 배치 패딩은 Torchvision에 맡긴다."""
    from torchvision.models.detection.transform import GeneralizedRCNNTransform

    class OriginalSizeTransform(GeneralizedRCNNTransform):
        def resize(self, image, target=None):
            return image, target

    return OriginalSizeTransform(transform.min_size, transform.max_size, transform.image_mean,
                                 transform.image_std, size_divisible=transform.size_divisible)


def synchronize_training_device(torch_module, device):
    """GPU 작업 완료를 단계 경계에서만 기다려 실제 경과 시간을 측정한다."""
    selected = torch_module.device(device)
    if selected.type == "cuda":
        torch_module.cuda.synchronize(selected)
    elif selected.type == "mps":
        torch_module.mps.synchronize()


def format_elapsed_time(seconds):
    """숫자 기록은 초로 보존하고 터미널에서는 시:분:초로 읽기 쉽게 보여 준다."""
    total = max(0, int(round(seconds)))
    hours, remainder = divmod(total, 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


class EpochTiming:
    """완료한 에포크의 시간 기록을 추론·보고서 생성 전에 보존한다."""

    fields = ("epoch", "train_seconds", "validation_seconds", "diagnostic_seconds",
              "epoch_seconds", "elapsed_training_seconds")
    scope = ("첫 에포크 시작부터 마지막 완료 에포크 종료까지의 실제 경과 시간. "
             "학습·검증·추가 진단·가중치 저장·에포크 사이 기록 시간을 포함하며 "
             "모델 준비·최종 최고 가중치 재평가·테스트 추론·제출 CSV·보고서는 제외.")

    def __init__(self, work, *, synchronize=None, clock=None):
        from time import perf_counter

        self.work = Path(work)
        self.synchronize = synchronize or (lambda: None)
        self.clock = clock or perf_counter
        self.rows = []
        self.started = self.epoch_started = None
        self.active_epoch = None
        self.status = "running"

    def mark(self):
        self.synchronize()
        return self.clock()

    def begin_epoch(self, epoch):
        if self.active_epoch is not None or self.status == "completed":
            raise RuntimeError("이전 에포크 시간 기록을 끝낸 뒤 다음 에포크를 시작해야 합니다.")
        if isinstance(epoch, bool) or not isinstance(epoch, int) or epoch < 1:
            raise ValueError("시간 기록의 에포크 번호는 1 이상의 정수여야 합니다.")
        if self.rows and epoch <= self.rows[-1]["epoch"]:
            raise ValueError("에포크 시간을 중복하거나 역순으로 기록할 수 없습니다.")
        self.epoch_started = self.mark()
        if self.started is None:
            self.started = self.epoch_started
        self.active_epoch = epoch
        return self.epoch_started

    def record_epoch(self, *, train_seconds, validation_seconds, diagnostic_seconds=0.0):
        if self.active_epoch is None:
            raise RuntimeError("시작하지 않은 에포크의 시간을 기록할 수 없습니다.")
        ended = self.mark()
        row = dict(epoch=self.active_epoch, train_seconds=float(train_seconds),
                   validation_seconds=float(validation_seconds), diagnostic_seconds=float(diagnostic_seconds),
                   epoch_seconds=ended - self.epoch_started, elapsed_training_seconds=ended - self.started)
        if any(not math.isfinite(row[key]) or row[key] < 0 for key in self.fields[1:]):
            raise ValueError("소요 시간은 유한한 0 이상의 초 단위 값이어야 합니다.")
        # 한 에포크씩 저장하므로 최종 테스트 추론이 실패해도 이미 측정한 시간은 남는다.
        with (self.work / "epoch_times.csv").open("a" if self.rows else "w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=self.fields)
            if not self.rows:
                writer.writeheader()
            writer.writerow(row)
        self.rows.append(row)
        self.active_epoch = None
        self._save_summary()
        return row

    def summary(self):
        durations = [row["epoch_seconds"] for row in self.rows]
        return dict(schema_version=1, status=self.status, epochs_completed=len(self.rows),
                    training_total_seconds=self.rows[-1]["elapsed_training_seconds"] if self.rows else None,
                    epoch_seconds_mean=math.fsum(durations) / len(durations) if durations else None,
                    epoch_seconds_min=min(durations) if durations else None,
                    epoch_seconds_max=max(durations) if durations else None,
                    train_seconds_total=math.fsum(row["train_seconds"] for row in self.rows),
                    validation_seconds_total=math.fsum(row["validation_seconds"] for row in self.rows),
                    diagnostic_seconds_total=math.fsum(row["diagnostic_seconds"] for row in self.rows),
                    timing_scope=self.scope)

    def _save_summary(self):
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.work,
                                             prefix=".timing-", suffix=".tmp", delete=False) as file:
                temporary = Path(file.name)
                json.dump(self.summary(), file, ensure_ascii=False, indent=2, allow_nan=False)
                file.write("\n")
            temporary.replace(self.work / "timing.json")
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def complete(self):
        if self.active_epoch is not None or not self.rows:
            raise RuntimeError("완료한 에포크가 있어야 전체 학습 시간을 확정할 수 있습니다.")
        # 마지막 에포크 끝에서 멈춘 값을 사용한다. 이 함수 뒤의 추론 시간을 더하지 않는다.
        self.status = "completed"
        self._save_summary()
        return self.summary()


def plateau_scheduler_settings():
    """검증 mAP50–95의 개선 여부로 다음 에포크 학습률을 조절하는 설정."""
    return dict(mode="max", patience=2, factor=0.5, cooldown=3,
                threshold=0.001, threshold_mode="abs", min_lr=0.00001, eps=1e-8)


def run_model(args, train_rows, val_rows, test_rows, raw_ids, work, device, *,
              target=faster_target, loss_fn=total_loss, step_fn=update_weights, decode=decode_output):
    from time import perf_counter
    import torch
    from torch.utils.data import DataLoader
    from torchvision.models.detection import FasterRCNN_MobileNet_V3_Large_FPN_Weights, fasterrcnn_mobilenet_v3_large_fpn
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

    def loader(rows, shuffle=False):
        return DataLoader(PillDataset(rows, target), batch_size=args.batch_size, shuffle=shuffle,
                          collate_fn=detection_batch, num_workers=args.num_workers)

    train_loader, val_loader = loader(train_rows, True), loader(val_rows)
    train_eval_loader = loader(train_rows)  # 검증과 동일한 전처리, 원래 사진 순서, 마지막 배치도 포함
    val_classes = {cid for row in val_rows for cid in row["labels"]}
    common_classes = sorted({cid for row in train_rows for cid in row["labels"]} & val_classes)
    if args.train_eval_every and not common_classes:
        raise ValueError("학습·검증 양쪽에 정답이 있는 공통 약 종류가 없어 mAP 쌍을 계산할 수 없습니다.")
    original_size = getattr(args, "image_size_mode", None) == "original" or args.image_size == "original"
    # 서로 다른 긴 변이 섞여 있는 original 모드에서도 아래의 전처리가 각 사진의 크기를 보존한다.
    resize_limit = args.image_size if isinstance(args.image_size, int) else max(train_rows[0]["width"], train_rows[0]["height"])
    model = fasterrcnn_mobilenet_v3_large_fpn(
        weights=FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT, min_size=resize_limit, max_size=resize_limit,
        box_score_thresh=args.conf_threshold, box_detections_per_img=args.max_detections)
    if original_size:
        model.transform = keep_original_size(model.transform)
    train_shapes = set()

    def record_training_shape(transform, inputs, output):
        if transform.training:
            image_list, _ = output
            height, width = image_list.tensors.shape[-2:]
            if not train_shapes:
                print(f"첫 학습 배치 | 패딩 전 (가로×세로) {[(w, h) for h, w in image_list.image_sizes]}"
                      f" | 패딩 후 {width}×{height}", flush=True)
            train_shapes.add((int(width), int(height)))

    shape_hook = model.transform.register_forward_hook(record_training_shape)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, len(raw_ids) + 1)
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    scheduler_mode = getattr(args, "lr_scheduler", "plateau")
    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **plateau_scheduler_settings())
                 if scheduler_mode == "plateau" else None)
    initial_lr = float(optimizer.param_groups[0]["lr"])
    lr_reduction_epochs = []
    best_epoch_lr_used = None
    print(f"학습률 설정 | 초기 {initial_lr:.8g} | 조절 {scheduler_mode}"
          + (" | 검증 mAP50–95 기준" if scheduler is not None else " | 고정 학습률"), flush=True)
    best_score, best_epoch, best_path = -1.0, None, work / "best_faster_rcnn.pt"
    timing = EpochTiming(work, synchronize=lambda: synchronize_training_device(torch, device))
    started = perf_counter()
    for epoch in range(1, args.epochs + 1):
        epoch_started = timing.begin_epoch(epoch)
        # 현재 에포크에서 실제 가중치 갱신에 쓰는 값이다. 종료 후 next_lr와 구분한다.
        lr_used = float(optimizer.param_groups[0]["lr"])
        model.train()
        weighted_train_loss, train_images = 0.0, 0
        for images, targets, _ in train_loader:
            images = [image.to(device) for image in images]
            targets = [{key: value.to(device) for key, value in target.items()} for target in targets]
            losses = model(images, targets)
            loss = loss_fn(losses)
            batch_loss = loss.detach().item()
            if not math.isfinite(batch_loss):
                raise ValueError(f"{epoch}번째 epoch에서 손실이 무한대 또는 NaN입니다.")
            weighted_train_loss += batch_loss * len(images)
            train_images += len(images)
            step_fn(loss, optimizer)
        train_finished = timing.mark()
        train_seconds = train_finished - epoch_started
        val_predictions = predict(model, val_loader, device, decode)
        scores = evaluate(val_rows, val_predictions, include_pr=True, num_classes=len(raw_ids))
        validation_seconds = timing.mark() - train_finished
        score = scores["map50_95"]
        if score > best_score:
            best_score, best_epoch = score, epoch
            best_epoch_lr_used = lr_used
            torch.save(model.state_dict(), best_path)
        row = {"epoch": epoch, **scores, "train_loss": weighted_train_loss / train_images,
               "lr_used": lr_used, "next_lr": lr_used, "lr_reduced": 0}
        fields = ["epoch", "map50", "map50_95", "map75_95", "train_loss", "train_common_map50_95",
                  "val_common_map50_95", "train_eval_loss", "val_eval_loss", "diagnostic_seconds",
                  "precision", "recall", "f1_score", "pr_conf_threshold", "lr_used", "next_lr", "lr_reduced"]
        interval = args.train_eval_every
        measured = interval > 0 and (epoch == 1 or epoch == args.epochs or epoch % interval == 0)
        # 기록 저장은 finally에서 수행해 진단 중에 중단되어도 이미 계산한 기본 측정치를 보존한다.
        try:
            if measured:
                diagnostic_start = timing.mark()
                with diagnostic_random_state(device, args.seed):
                    train_predictions = predict(model, train_eval_loader, device, decode)
                    row["train_common_map50_95"] = evaluate(
                        train_rows, train_predictions, category_ids=common_classes, num_classes=len(raw_ids))["map50_95"]
                    # 검증에 나온 모든 종류가 공통 종류이면 이미 계산한 검증 점수를 재사용한다.
                    row["val_common_map50_95"] = score if set(common_classes) == val_classes else evaluate(
                        val_rows, val_predictions, category_ids=common_classes, num_classes=len(raw_ids))["map50_95"]
                    if args.loss_eval_enabled:
                        row.update(diagnostic_losses(model, (("train_eval_loss", train_eval_loader),
                                                             ("val_eval_loss", val_loader)), device, loss_fn))
                row["diagnostic_seconds"] = timing.mark() - diagnostic_start
            # 모든 가중치 갱신과 검증이 끝난 뒤 다음 에포크의 학습률을 결정한다.
            # scheduler의 threshold는 위 best 가중치 저장 조건(strict >)과 별개다.
            if scheduler is not None:
                scheduler.step(score)
            next_lr = float(optimizer.param_groups[0]["lr"])
            row["next_lr"] = next_lr
            row["lr_reduced"] = int(next_lr < lr_used)
            if row["lr_reduced"]:
                lr_reduction_epochs.append(epoch)
        finally:
            with (work / "epoch_metrics.csv").open("a", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=fields)
                if epoch == 1:
                    writer.writeheader()
                writer.writerow(row)
        epoch_time = timing.record_epoch(train_seconds=train_seconds, validation_seconds=validation_seconds,
                                         diagnostic_seconds=row.get("diagnostic_seconds", 0.0))
        message = (f"epoch {epoch}/{args.epochs} | 학습 평균 loss {row['train_loss']:.4f} | 검증 mAP50–95 {score:.4f}"
                   f" | Precision {scores['precision']:.4f} / Recall {scores['recall']:.4f}"
                   f" | LR 사용 {row['lr_used']:.8g} / 다음 {row['next_lr']:.8g}")
        if row["lr_reduced"]:
            message += " (LR 감소)"
        if measured:
            message += (f" | 공통 {len(common_classes)}종 mAP 학습 {row['train_common_map50_95']:.4f}"
                        f" / 검증 {row['val_common_map50_95']:.4f} | 추가 측정 {row['diagnostic_seconds']:.1f}초")
            if args.loss_eval_enabled:
                message += f" | 고정 가중치 loss 학습 {row['train_eval_loss']:.4f} / 검증 {row['val_eval_loss']:.4f}"
        message += (f" | 에포크 소요 {format_elapsed_time(epoch_time['epoch_seconds'])}"
                    f" / 누적 {format_elapsed_time(epoch_time['elapsed_training_seconds'])}")
        print(message, flush=True)
    shape_hook.remove()
    train_time_sec = perf_counter() - started
    timing_summary = timing.complete()
    print(f"학습 시간 기록 | 완료 {timing_summary['epochs_completed']}에포크 | "
          f"전체 {format_elapsed_time(timing_summary['training_total_seconds'])} | "
          f"에포크 평균 {format_elapsed_time(timing_summary['epoch_seconds_mean'])} | "
          f"{work / 'epoch_times.csv'}", flush=True)

    model.load_state_dict(torch.load(best_path, map_location="cpu", weights_only=True))
    started = perf_counter()
    val_predictions = predict(model, val_loader, device, decode)
    inference_time_ms = (perf_counter() - started) * 1000 / len(val_rows)
    test_predictions = predict(model, loader(test_rows), device, decode) if test_rows else {}
    missing = [row for row in test_rows if not test_predictions[row["name"]]]
    if missing:
        model.roi_heads.score_thresh = 0.0
        for name, objects in predict(model, loader(missing), device, decode).items():
            if objects:
                test_predictions[name] = [max(objects, key=lambda item: item[1])]
    return val_predictions, test_predictions, dict(
        best_epoch=best_epoch, best_weights_path=str(best_path),
        train_batch_size=train_loader.batch_size, train_batch_shapes_wh=[list(shape) for shape in sorted(train_shapes)],
        train_time_sec=train_time_sec, inference_time_ms=inference_time_ms, **timing_summary,
        lr_scheduler=scheduler_mode, initial_lr=initial_lr, last_epoch_lr_used=lr_used,
        final_next_lr=float(optimizer.param_groups[0]["lr"]), best_epoch_lr_used=best_epoch_lr_used,
        lr_reduction_count=len(lr_reduction_epochs), lr_reduction_epochs=lr_reduction_epochs)


def validation_ids(rows):
    # 팀 번호가 확정되기 전 쓰는 규칙. 검증 사진 이름을 정렬한 뒤 1부터 매긴다.
    return {name: i for i, name in enumerate(sorted(row["name"] for row in rows), 1)}


def xywh(box):
    x1, y1, x2, y2 = box
    return [x1, y1, x2 - x1, y2 - y1]


def checked_objects(rows, predictions, image_ids, *, num_classes=56):
    """같은 사진에서 나온 번호·점수·원본 상자가 함께 움직여야 한다."""
    import numpy as np

    if set(predictions) != set(image_ids):
        raise ValueError("예측 파일명 목록이 대상 사진 목록과 다릅니다.")
    for row in rows:
        for class_id, score, box in predictions[row["name"]]:
            x1, y1, x2, y2 = box
            if not (0 <= x1 < x2 <= row["width"] and 0 <= y1 < y2 <= row["height"]
                    and isinstance(class_id, (int, np.integer)) and 0 <= class_id < num_classes and 0 <= score <= 1):
                raise ValueError(f"예측의 원본 좌표·번호·점수를 확인하세요: {row['name']}")
            yield image_ids[row["name"]], (int(class_id), float(score), box)


def convert_predictions(rows, predictions, image_ids, *, num_classes=56):
    return [dict(image_id=image_id, class_id=class_id, bbox=xywh(box), score=score)
            for image_id, (class_id, score, box) in checked_objects(rows, predictions, image_ids, num_classes=num_classes)]


def validation_precision_recall(scorer):
    """COCO의 IoU 0.50 매칭에서 정답이 있는 약 종류별 P/R/F1을 같은 비중으로 평균 낸다."""
    import numpy as np

    no_detections = dict(precision=0.0, recall=0.0, f1_score=0.0, pr_conf_threshold=None)
    area_all = scorer.params.areaRng[scorer.params.areaRngLbl.index("all")]
    iou_index = list(scorer.params.iouThrs).index(0.5)
    by_class = defaultdict(list)
    for image_eval in scorer.evalImgs:
        if image_eval is not None and image_eval["aRng"] == area_all:
            by_class[image_eval["category_id"]].append(image_eval)

    per_class = []
    for images in by_class.values():
        gt_count = sum(np.count_nonzero(img["gtIgnore"] == 0) for img in images)
        if gt_count == 0:
            continue
        scores = np.concatenate([img["dtScores"] for img in images])
        matched = np.concatenate([img["dtMatches"][iou_index] > 0 for img in images])
        included = np.concatenate([img["dtIgnore"][iou_index] == 0 for img in images])
        scores, matched = scores[included], matched[included]
        order = np.argsort(-scores, kind="stable")
        per_class.append((scores[order], matched[order], gt_count))

    if not any(scores.size for scores, _, _ in per_class):
        return no_detections
    # 전체 종류에 동일한 기준을 사용한다. 점수가 같은 상자는 한꺼번에 포함한다.
    thresholds = np.unique(np.concatenate([scores for scores, _, _ in per_class]))[::-1]
    precision, recall, f1 = np.zeros((3, len(thresholds)))
    for scores, matched, gt_count in per_class:
        kept = np.searchsorted(-scores, -thresholds, side="right")
        correct = np.r_[0, matched.cumsum()][kept]
        precision += correct / np.maximum(kept, 1)  # 예측이 한 건도 없는 종류는 0
        recall += correct / gt_count
        f1 += 2 * correct / (kept + gt_count)

    precision /= len(per_class)
    recall /= len(per_class)
    f1 /= len(per_class)
    # 평균 F1 동점이면 더 높은 신뢰도 기준을 기록한다.
    best = np.flatnonzero(np.isclose(f1, f1.max(), rtol=1e-12, atol=1e-14))[0]
    return dict(precision=float(precision[best]), recall=float(recall[best]),
                f1_score=float(f1[best]), pr_conf_threshold=float(thresholds[best]))


def evaluate(val_rows, predictions, *, include_pr=False, category_ids=None, num_classes=56):
    """팀 COCO 평가. category_ids는 채점할 팀 번호(0부터)만 제한하며 모든 사진을 평가에 남긴다."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    image_ids = validation_ids(val_rows)
    class_ids = sorted({cid for row in val_rows for cid in row["labels"]})
    if category_ids is not None and (not category_ids or not set(category_ids).issubset(class_ids)):
        raise ValueError("채점할 모든 약 종류의 정답이 해당 분할에 있어야 합니다.")
    records = convert_predictions(val_rows, predictions, image_ids, num_classes=num_classes)
    if not records:
        result = dict(map50=0.0, map50_95=0.0, map75_95=0.0)
        if include_pr:
            result.update(precision=0.0, recall=0.0, f1_score=0.0, pr_conf_threshold=None)
        return result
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
        if category_ids is not None:
            scorer.params.catIds = sorted(set(category_ids))
        scorer.evaluate()
        scorer.accumulate()
    precision = scorer.eval["precision"][:, :, :, 0, -1]  # 전체 크기, 최대 100개
    def average(values):
        return float(values[values >= 0].mean())
    result = dict(map50=average(precision[0]), map50_95=average(precision), map75_95=average(precision[5:]))
    if include_pr:
        result.update(validation_precision_recall(scorer))
    return result


def submission_row(annotation_id, image_id, prediction, raw_ids):
    class_id, score, box = prediction
    return [annotation_id, image_id, raw_ids[class_id], *xywh(box), score]


def write_submission(path, test_rows, predictions, raw_ids, make_row=submission_row):
    """테스트 사진 번호·원래 약 종류 번호·원본 픽셀 XYWH로 구성한 8열 CSV."""
    path = Path(path)
    validate_test_rows(test_rows)
    stems = {row["name"]: Path(row["name"]).stem for row in test_rows}
    if any(not stem.isascii() or not stem.isdecimal() for stem in stems.values()):
        raise ValueError("테스트 사진 파일명에는 숫자 image_id가 필요합니다.")
    image_ids = {name: int(stem) for name, stem in stems.items()}
    if len(set(image_ids.values())) != len(test_rows) or any(not predictions.get(name) for name in image_ids):
        raise ValueError("테스트 사진 번호에 중복이나 예측 누락이 있습니다.")
    csv_rows = [make_row(i, image_id, obj, raw_ids) for i, (image_id, obj)
                in enumerate(checked_objects(test_rows, predictions, image_ids, num_classes=len(raw_ids)), 1)]
    temporary = None
    try:
        # 모든 검사가 끝난 새 파일만 교체해 기존 제출 파일이 중간에 잘리지 않게 한다.
        with tempfile.NamedTemporaryFile(mode="w", newline="", encoding="utf-8", dir=path.parent,
                                         prefix=".submission_", suffix=".tmp", delete=False) as f:
            temporary = Path(f.name)
            writer = csv.writer(f)
            writer.writerow(["annotation_id", "image_id", "category_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h", "score"])
            writer.writerows(csv_rows)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f"제출 CSV 저장 | 테스트 {len(test_rows)}장 / 예측 {len(csv_rows)}개 | {path}", flush=True)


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


def comparison_score(value):
    """누락·범위 오류와 실제 검증 점수 0을 구분한다."""
    try:
        parsed = float(value)
    except (ValueError, TypeError):
        return None
    return parsed if 0 <= parsed <= 1 else None


def best_epoch_values(path, best_epoch):
    """이름으로 지정된 에포크 한 행만 읽는다. 정렬, 마지막 행, 다른 점수의 최고값으로 대체하지 않는다."""
    if best_epoch is None or not path.is_file():
        return {}
    try:
        epoch = float(best_epoch)
        if not epoch.is_integer() or epoch < 1:
            return {}
        result = {}
        with path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                row = {str(k).strip().lower(): v for k, v in row.items()}
                try:
                    recorded_epoch = float(row.get("epoch", ""))
                except (ValueError, TypeError):
                    continue
                if recorded_epoch == epoch:
                    result = row
        return result
    except (OSError, ValueError, TypeError, csv.Error) as error:
        print(f"에포크 기록을 읽을 수 없습니다: {path} ({error})", file=sys.stderr)
        return {}


def comparison_row(folder):
    """선택된 가중치의 측정치와 같은 실행의 설정을 한 행으로 모은다."""
    cfg = json.loads((folder / "config.json").read_text(encoding="utf-8-sig"))
    model = cfg["model_name"]
    is_faster = model == MODEL_NAME
    if not (is_faster or cfg.get("runner") == "pill_yolo_team" or re.fullmatch(r"yolo(?:26|11|12|v8|v9|v10|v5)[a-z]+", model)):
        return None
    met = json.loads((folder / "metrics.json").read_text(encoding="utf-8-sig"))
    if cfg.get("experiment_id") and met.get("experiment_id") and cfg["experiment_id"] != met["experiment_id"]:
        raise ValueError("config.json과 metrics.json의 실행 이름이 다릅니다.")
    map50, map50_95 = comparison_score(met.get("map50")), comparison_score(met.get("map50_95"))
    if map50 is None or map50_95 is None:
        raise ValueError("mAP50 및 mAP50–95에 0~1의 유효한 검증 점수가 필요합니다.")

    best_epoch = met.get("best_epoch")
    threshold = comparison_score(met.get("pr_conf_threshold"))
    if is_faster:
        precision = comparison_score(met.get("precision"))
        recall = comparison_score(met.get("recall"))
        history = folder / "epoch_metrics.csv"
        p_columns, r_columns = ("precision",), ("recall",)
        method = met.get("pr_method")
        input_mode = "original" if cfg.get("image_size_mode") == "original" else "long-edge"
    else:
        precision = comparison_score(met.get("ultralytics_precision"))
        recall = comparison_score(met.get("ultralytics_recall"))
        history = folder / "fit" / "results.csv"
        p_columns = ("metrics/precision(b)", "metrics/precision")
        r_columns = ("metrics/recall(b)", "metrics/recall")
        method = "Ultralytics box validation, IoU 0.50, smoothed mean F1"
        if cfg.get("image_size_mode") == "original":
            input_mode = "original"
        elif isinstance(cfg.get("rect"), bool):
            input_mode = "rect" if cfg["rect"] else "square"
        else:
            input_mode = None

    if precision is None or recall is None:
        epoch_row = best_epoch_values(history, best_epoch)
        for column in p_columns:
            if precision is None:
                precision = comparison_score(epoch_row.get(column))
        for column in r_columns:
            if recall is None:
                recall = comparison_score(epoch_row.get(column))
        if is_faster and threshold is None:
            threshold = comparison_score(epoch_row.get("pr_conf_threshold"))

    if precision is None and recall is None:
        method = None
    used_batch = met.get("train_batch_size")
    if used_batch is None and is_faster:
        used_batch = cfg.get("batch_size")  # 팀 Faster R-CNN의 로더는 설정된 고정 배치를 사용한다.
    sizes = met.get("train_batch_shapes_wh") or cfg.get("train_batch_shapes_wh") or []
    timing, _ = read_timing(folder, met)
    return dict(model=model, architecture=cfg.get("architecture"), dataset_mode=cfg.get("dataset_mode"),
                team_map50_95=map50_95, team_map50=map50, team_map75_95=comparison_score(met.get("map75_95")),
                precision=precision, recall=recall, pr_method=method, pr_conf_threshold=threshold,
                pr_iou=met.get("pr_iou") if is_faster else (0.50 if method else None),
                epochs_requested=cfg.get("epochs"), best_epoch=best_epoch, batch_requested=cfg.get("batch_size"),
                batch_actual=used_batch, image_size=cfg.get("image_size"), input_mode=input_mode,
                train_batch_shapes_wh=" / ".join(f"{width}x{height}" for width, height in sizes),
                seed=cfg.get("seed"), split_id=cfg.get("split_id") or met.get("split_id"),
                dataset_id=cfg.get("dataset_id") or met.get("dataset_id"), validation_images=met.get("num_eval_images"),
                validation_classes=met.get("num_val_classes"), optimizer=cfg.get("optimizer_name") or cfg.get("optimizer"),
                learning_rate=cfg.get("learning_rate"), device=cfg.get("device"), weights=cfg.get("pretrained_weights") or cfg.get("weights"),
                conf_threshold=cfg.get("conf_threshold"), max_detections=cfg.get("max_detections"),
                train_eval_every=cfg.get("train_eval_every"), eval_loss=cfg.get("loss_eval_enabled"),
                member=cfg.get("member_name"), run=str(folder),
                 post_nms=("native_only" if is_faster else "기록 없음" if "post_nms_iou" not in met else "off" if met["post_nms_iou"] is None else str(met["post_nms_iou"])),
                 post_training_diagnostic_seconds_total=met.get("post_training_diagnostic_seconds_total"),
                 post_training_diagnostic_status=met.get("post_training_diagnostic_status"),
                 **timing, **learning_rate_summary(cfg, met))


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


def show_comparison(roots):
    """실행 한 곳 또는 여러 결과 폴더를 읽는다. 같은 실행 폴더는 한 번만 집계한다."""
    if isinstance(roots, (str, Path)):
        roots = [roots]
    if not roots:
        defaults = [Path("runs"), Path("runs_combined")]
        roots = [p for p in defaults if p.is_dir()] or defaults
    roots = [Path(root).expanduser().resolve() for root in roots]
    rows, seen = [], set()
    for root in roots:
        for pattern in ("metrics.json", "*/metrics.json", "*/*/metrics.json"):
            for path in root.glob(pattern):
                folder = path.parent.resolve()
                if folder in seen or not (folder / "config.json").is_file():
                    continue
                seen.add(folder)
                try:
                    row = comparison_row(folder)
                    if row is not None:
                        rows.append(row)
                except (OSError, ValueError, TypeError, KeyError, AttributeError, csv.Error) as error:
                    print(f"검증 기록을 읽을 수 없습니다: {folder} ({error})", file=sys.stderr)
    if not rows:
        print("저장된 팀 검증 점수를 찾을 수 없습니다:", *roots)
        return
    rows.sort(key=lambda row: (-row["team_map50_95"], row["run"]))
    print("팀 로컬 검증 점수 (팀 mAP50–95 높은 순). 표의 - 및 CSV의 빈칸은 기록 없음입니다.")
    print("P/R은 검증 정답이 있는 약 종류별 평균입니다. Faster R-CNN은 COCO 매칭 후 관측 점수에서 평균 F1이 "
          "최대인 기준을, YOLO는 Ultralytics 검증 기준을 사용합니다. CSV의 pr_method에서 확인하세요.")
    if any(len({row[k] for row in rows if row[k]}) > 1 for k in ("split_id", "dataset_id", "dataset_mode")):
        print("데이터 또는 사진 분할이 다른 실험이 있습니다. 같은 데이터·분할의 행끼리 비교하세요.")
    if any(not row["split_id"] for row in rows):
        print("split이 -인 과거 실행은 당시의 팀 분할표로 확인하세요.")
    print("시간: 첫 에포크부터 마지막 에포크까지 검증·저장 및 에포크 내 진단을 포함합니다. YOLO의 학습 후 추가 진단은 별도 post_training_diagnostic_seconds_total이며 학습 총시간에 미포함됩니다.")
    print("과거 train_time_sec는 CSV의 legacy_train_time_sec 열에 별도로 보존하며 새 총시간으로 대체하지 않습니다.")
    print("model        mAP50–95   mAP50  mAP75–95  Precision  Recall  epochs  best  batch(req/used)  size  mode       seed  split     train_total  epoch_avg  scheduler  last_lr_used  member  run")
    for row in rows:
        scores = [f"{row[k]:.4f}" if row[k] is not None else "-"
                  for k in ("team_map50_95", "team_map50", "team_map75_95", "precision", "recall")]
        info = {k: "-" if v is None else str(v) for k,v in row.items()}
        batch = f"{info['batch_requested']}/{info['batch_actual']}"
        total = format_duration(row.get("training_total_seconds")) if row.get("training_total_seconds") is not None else "-"
        average = format_duration(row.get("epoch_seconds_mean")) if row.get("epoch_seconds_mean") is not None else "-"
        print(f"{info['model']:<11}  {scores[0]:>7}  {scores[1]:>6}  {scores[2]:>8}  {scores[3]:>9}  {scores[4]:>6}  "
              f"{info['epochs_requested']:>6}  {info['best_epoch']:>4}  {batch:^15}  {info['image_size']:>4}  "
              f"{info['input_mode']:<9}  {info['seed']:>4}  {info['split_id'][:8]:<8}  {total:>11}  {average:>9}  "
              f"{info['lr_scheduler']:>9}  {format_learning_rate(row.get('last_epoch_lr_used')):>12}  {info['member']}  {info['run']}")
    path = roots[0] / "team_comparison" / "comparison.csv"
    try:
        if not roots[0].is_dir():
            raise FileNotFoundError(roots[0])
        path.parent.mkdir(exist_ok=True)
        save_comparison_csv(rows, path)
    except OSError as error:
        print(f"비교 CSV를 저장할 수 없습니다: {path} ({error})", file=sys.stderr)
    else:
        print(f"팀 실험 결과표 {path}")


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset-dir", type=Path, help="확장 YOLO 묶음 폴더. 지정하면 해당 images·labels와 분할표로 학습·검증")
    parser.add_argument("--data-dir", type=Path, help="압축을 푼 대회 폴더. 생략 시 KaggleHub")
    parser.add_argument("--test-dir", type=Path, help="제출할 test_images 폴더 또는 대회 데이터 루트. 생략하면 프로젝트·KaggleHub 캐시에서 탐색")
    parser.add_argument("--split-csv", "--split-csv-path", dest="split_csv_path", type=Path, help="팀 dataset_split.csv")
    parser.add_argument("--data-yaml", "--data-yaml-path", dest="data_yaml_path", type=Path, help="로컬 팀 변환 폴더의 data.yaml")
    parser.add_argument("--class-map", "--class-mapping-path", dest="class_mapping_path", type=Path, help="기본 위치는 data.yaml 옆")
    parser.add_argument("--member-name", help="비교표와 설정 파일에 표시할 팀원 이름 (선택)")
    parser.add_argument("--device", help="기본 auto: CUDA가 있으면 cuda:0, 그 외 cpu. 직접 지정 예: cuda:0, cpu")
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", "--batch", dest="batch_size", type=int, default=DEFAULT_BATCH)
    parser.add_argument("--image-size", "--size", dest="image_size", type=parse_image_size, default=640, metavar="N|original",
                        help="비율을 유지할 긴 변 (기본 640) 또는 원본 크기 보존 original")
    parser.add_argument("--learning-rate", "--lr", dest="learning_rate", type=float, default=DEFAULT_LR)
    parser.add_argument("--lr-scheduler", choices=("plateau", "none"), default="plateau",
                        help="검증 mAP50–95 정체 시 학습률 조절 plateau (기본), 또는 고정 학습률 none")
    parser.add_argument("--num-workers", "--workers", dest="num_workers", type=int, default=2)
    parser.add_argument("--train-eval-every", type=int, default=5, metavar="N",
                        help="학습·검증 추가 측정 간격. 첫·마지막과 N의 배수에서 측정, 0이면 추가 측정 생략 (기본 5)")
    parser.add_argument("--eval-loss", dest="loss_eval_enabled", action=argparse.BooleanOptionalAction, default=True,
                        help="추가 측정일에 같은 가중치로 학습·검증 진단 손실을 계산 (기본 켜짐, --no-eval-loss로 끔)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--conf-threshold", type=float, default=0.001)
    parser.add_argument("--max-detections", type=int, default=100)
    parser.add_argument("--out", type=Path, help="기본 runs/faster_rcnn (확장 데이터는 runs_combined/faster_rcnn)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compare", type=Path, nargs="*", metavar="결과폴더",
                      help="팀 mAP·Precision·Recall 비교. 경로를 생략하면 runs와 runs_combined를 읽고 첫 결과 폴더의 team_comparison/comparison.csv에 저장")
    mode.add_argument("--report", type=Path, nargs="*", metavar="실행또는결과폴더",
                      help="저장된 기록으로 프로젝트 루트 overfit_report에 새 보고서와 .zip 생성. 여러 폴더 동시 지정 가능, 생략 시 runs_combined/faster_rcnn")
    mode.add_argument("--make-submission", type=Path, metavar="실행폴더",
                      help="해당 실행의 best_faster_rcnn.pt와 저장 설정으로 submission.csv만 생성")
    mode.add_argument("--check-split", action="store_true", help="분할표만 확인")
    mode.add_argument("--audit-only", action="store_true", help="정답·분할·번호 일치 여부까지 확인")
    mode.add_argument("--submit", action="store_true", help="학습 후 Kaggle에 1회 제출하고 공개 점수 조회")
    args = parser.parse_args(argv)
    if args.compare is not None:
        if not args.compare and args.out is not None:
            args.compare = [args.out]
        return args
    if args.report is not None or args.make_submission is not None:
        return args
    if min(args.epochs, args.batch_size, args.max_detections) < 1 or args.num_workers < 0:
        parser.error("학습 횟수·배치·해상도·최대 탐지 수는 양수여야 하고 작업자 수는 0 이상입니다.")
    if args.train_eval_every < 0:
        parser.error("--train-eval-every는 0 이상의 정수여야 합니다.")
    if not 0 <= args.conf_threshold < 1 or not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("신뢰도는 [0,1), 학습률은 유한한 양수여야 합니다.")
    args.dataset_mode = "combined" if args.dataset_dir else "competition"
    args.out = (args.out or Path("runs_combined" if args.dataset_dir else "runs") / MODEL_NAME).expanduser()
    if args.dataset_dir:
        if args.data_dir:
            parser.error("확장 학습은 --dataset-dir, 제출 사진 위치는 --test-dir로 지정하세요. --data-dir는 원본 학습용입니다.")
        args.dataset_dir = args.dataset_dir.expanduser().resolve()
        if args.out.resolve().is_relative_to(args.dataset_dir):
            parser.error("학습 결과 폴더 --out은 확장 데이터 폴더 밖에 지정하세요.")
        for dest, filename in (("data_yaml_path", "data.yaml"), ("class_mapping_path", "class_map.json")):
            supplied = getattr(args, dest)
            required = args.dataset_dir / filename
            if supplied is not None and supplied.expanduser().resolve() != required.resolve():
                parser.error(f"확장 자료는 묶음 안의 {required}을 사용합니다. 원본 데이터 옵션을 확인하세요.")
            setattr(args, dest, required)
        return args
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
    config.update(experiment_id=experiment_id, runner="pill_faster_rcnn_team", model_name=MODEL_NAME,
                  architecture=ARCHITECTURE, pretrained_weights=WEIGHTS_NAME,
                  optimizer_name="AdamW",
                  preprocessing=("RGB float32 [0,1], Torchvision 기본 정규화, 원본 크기 유지·배치 패딩"
                                 if args.image_size_mode == "original" else PREPROCESSING), best_model_selection=BEST_RULE,
                  device=device, gpu_name=torch.cuda.get_device_name(device) if device.startswith("cuda") else None,
                  framework_version={pkg: version(pkg) for pkg in FRAMEWORK_PACKAGES}, git_commit=git_commit)
    scheduler_mode = getattr(args, "lr_scheduler", "plateau")
    config.update(lr_scheduler=scheduler_mode,
                  lr_scheduler_name="ReduceLROnPlateau" if scheduler_mode == "plateau" else None,
                  lr_scheduler_monitor="val_map50_95" if scheduler_mode == "plateau" else None,
                  lr_scheduler_settings=plateau_scheduler_settings() if scheduler_mode == "plateau" else {},
                  lr_scheduler_step_timing="epoch_end_after_validation" if scheduler_mode == "plateau" else None)
    save_json(work / "config.json", config)


if __name__ == "__main__":
    main()
