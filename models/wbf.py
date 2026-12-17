"""WBF helpers adapted from the team ensemble code."""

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


