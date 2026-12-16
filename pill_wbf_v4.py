"""v4 검증 및 테스트 이미지에 세 모델을 추론하고 WBF로 결합한다."""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

from PIL import Image
from ultralytics import YOLO

from pill_wbf_ensemble import FastCocoScorer, inspect_val_bundle, search_optimal_weights, wbf_fuse_image


RUNS = (
    ("yolo26m", "yolo26m_20261214T083412336571Z", "best_map75_95.pt", 1280, 4),
    ("yolo26m", "yolo26m_20261214T040843834238Z", "best.pt", 1280, 4),
    ("yolo12m", "yolo12m_20261215T011604042701Z", "best_map75_95.pt", 640, 8),
)


def infer(model, rows, class_names, image_size, batch, device):
    paths = [str(row["path"]) for row in rows]
    expected = {str(Path(path).resolve()) for path in paths}
    predictions = {}
    for start in range(0, len(paths), batch):
        batch_paths = paths[start:start + batch]
        results = model.predict(source=batch_paths, imgsz=image_size, batch=batch, device=device,
                                conf=0.001, max_det=100, stream=True, verbose=False)
        for result in results:
            path = str(Path(result.path).resolve())
            if path not in expected or path in predictions:
                raise ValueError(f"예상하지 못한 이미지 또는 중복 예측: {path}")
            boxes = result.boxes.cpu()
            predictions[path] = [
                {"category_id": int(class_names[int(cls)]), "score": float(score),
                 "xyxy": [float(value) for value in box]}
                for cls, score, box in zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist())
            ]
    if set(predictions) != expected:
        raise ValueError(f"예측 누락 이미지: {len(expected - set(predictions))}장")
    return predictions


def combine(rows, model_predictions, weights):
    return {
        row["name"]: wbf_fuse_image(
            [pred[str(row["path"].resolve())] for pred in model_predictions],
            weights, row["width"], row["height"], iou_thr=0.55,
        )
        for row in rows
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--split-csv", type=Path, required=True)
    parser.add_argument("--test-dir", type=Path, required=True)
    parser.add_argument("--device", default="0")
    parser.add_argument("--out", type=Path, default=Path("runs_wbf"))
    args = parser.parse_args()

    class_names, audit, val_rows = inspect_val_bundle(args.dataset_dir, args.split_csv)
    if len(val_rows) != 326:
        raise ValueError(f"검증 이미지 수 확인 필요: {len(val_rows)}장")
    test_paths = sorted(p for p in args.test_dir.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
    if len(test_paths) != 842:
        raise ValueError(f"테스트 이미지 수 확인 필요: {len(test_paths)}장")
    test_rows = []
    for path in test_paths:
        with Image.open(path) as image:
            width, height = image.size
        test_rows.append({"name": path.name, "path": path, "width": width, "height": height,
                          "image_id": int(path.stem)})
    if len({row["image_id"] for row in test_rows}) != len(test_rows):
        raise ValueError("중복된 테스트 이미지 번호가 있습니다.")
    test_rows.sort(key=lambda row: row["image_id"])

    val_predictions, test_predictions, provenance = [], [], []
    for model_name, run_name, weight_name, image_size, batch in RUNS:
        run = Path("runs") / model_name / run_name
        weight_path = run / "fit" / "weights" / weight_name
        classes = json.loads((run / "classes.json").read_text(encoding="utf-8-sig"))
        saved_names = {int(item["class_id"]): str(item["category_id"]) for item in classes}
        if saved_names != class_names:
            raise ValueError(f"클래스 연결표 불일치: {run}")
        saved_val = json.loads((run / "val_image_ids.json").read_text(encoding="utf-8-sig"))
        if set(saved_val) != {row["name"] for row in val_rows}:
            raise ValueError(f"검증 이미지 목록 불일치: {run}")
        if not weight_path.is_file():
            raise FileNotFoundError(weight_path)
        print(f"검증 및 테스트 추론: {weight_path}", flush=True)
        model = YOLO(str(weight_path))
        pairs = enumerate(model.names) if isinstance(model.names, list) else model.names.items()
        if {int(key): str(value) for key, value in pairs} != class_names:
            raise ValueError(f"가중치 내부 클래스 연결표 불일치: {weight_path}")
        val_predictions.append(infer(model, val_rows, class_names, image_size, batch, args.device))
        test_predictions.append(infer(model, test_rows, class_names, image_size, batch, args.device))
        provenance.append(str(weight_path.resolve()))
        del model

    allowed_cats = {int(value) for value in class_names.values()}
    scorer = FastCocoScorer(val_rows, allowed_cats)
    models = []
    single_scores = {}
    for index, prediction in enumerate(val_predictions):
        keyed = {row["name"]: prediction[str(row["path"].resolve())] for row in val_rows}
        alias = f"model_{index + 1}"
        single_scores[alias] = scorer.score(keyed)
        models.append({"alias": alias, "val_predictions": keyed})
        print(f"모델 {index + 1} 검증: {single_scores[alias]}", flush=True)
    print("검증 예측으로 WBF 모델 비중 탐색 중...", flush=True)
    weights, searched_score, searched_count, search_meta = search_optimal_weights(
        val_rows, models, allowed_cats, single_scores, iou_thr=0.55,
        score_power=1.0, skip_box_thr=0.0, max_det=100, post_nms_iou=None,
        metric_target="map75_95", allow_zero_weight=True, max_weight_ratio=6.0,
        scorer=scorer,
    )
    print(f"선택된 비중: {weights} | 비교한 조합: {searched_count}개", flush=True)
    fused_val = combine(val_rows, val_predictions, weights)
    val_score = scorer.score(fused_val)
    print(f"WBF 검증: {val_score}", flush=True)
    fused_test = combine(test_rows, test_predictions, weights)

    output = args.out / datetime.now().strftime("wbf_%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    submission = output / "submission.csv"
    with submission.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["annotation_id", "image_id", "category_id", "bbox_x", "bbox_y", "bbox_w", "bbox_h", "score"])
        annotation_id = 0
        for row in test_rows:
            for item in fused_test[row["name"]]:
                x1, y1, x2, y2 = item["xyxy"]
                annotation_id += 1
                writer.writerow([annotation_id, row["image_id"], item["category_id"], x1, y1,
                                 x2 - x1, y2 - y1, item["score"]])
    (output / "summary.json").write_text(json.dumps({"models": provenance, "weights": weights,
        "dataset_id": audit["dataset_id"], "split_id": audit["split_id"],
        "validation": val_score, "single_model_scores": single_scores,
        "searched_combinations": searched_count, "search": search_meta}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"저장 완료: {submission.resolve()}")


if __name__ == "__main__":
    main()
