# `model/ensemble` — 다중 모델 WBF 앙상블 및 제출 CSV 모음

> **기준 데이터셋**: `datasets_v4` (Val 326장 / 1,214객체, Test 842장, 118클래스, `split=fff1e9fe2c`) · **공식 지표**: `mAP75–95`

이 브랜치는 서로 다른 아키텍처(YOLO26 · YOLO11 · Faster R-CNN v2 · 3-Stage Cascade R-CNN)의 예측 박스를 정밀 융합하는 **WBF(Weighted Boxes Fusion) 앙상블 파이프라인**과 단계별 **앙상블 Kaggle 제출 CSV**를 정리한 브랜치입니다.

---

## 폴더 및 파일 구성

```text
├── README.md
└── ensemble/
    ├── pill_wbf_ensemble.py                             # WBF 다중 모델 가중치 자동 탐색 & Test 제출 생성기
    └── submissions/                                     # 앙상블 실험별 Kaggle 제출 CSV (7종)
        ├── submission_wbf_ensemble.csv                  # 1차 구 YOLO 3모델 (26n:26s:11s = 1:5:3) — 개인 최고 LB 0.99832
        ├── submission_4앙상블_2회차.csv                   # 초기 4모델 WBF 실험 제출본
        ├── submission_v4_4Ensemble_repeat.csv           # 4호기 재학습(unsharp) 4모델 WBF 실험본
        ├── submission_26s_11m_frcnn_best.csv            # 3차 이종 3모델 (26s:11m:frcnn_v2 = 1:1.5:1) — LB 0.99828
        ├── submission_11m_26s_11l_frcnn_4앙상블.csv      # 4차 이종 4모델 (26s:11m:11l:frcnn_v2 = 4:5:1:4) — Val 0.99637 / LB 0.99765
        ├── cascade_11m_26s_3앙상블.csv                   # 5차 이종 3모델 (cascade:11m:26s = 2:1.25:1, skip-box 0.05) — LB 0.99729
        └── YOLO는분류_Cascade는좌표보정.csv              # Decoupled Refinement (YOLO 3모델 분류 + Cascade 좌표 40%) — Val AP95 0.9861(12실패) / LB 0.99748
```

---

## 주요 파일 설명

- **`ensemble/pill_wbf_ensemble.py`**:
  - 각 모델 실행 폴더의 `validation_predictions.json`과 `submission.csv`(SHA256 해시 검증)를 재사용해 **GPU 추론 없이 수 초 만에 WBF 검증 및 제출 CSV 생성**.
  - 검증셋(326장) 과적합을 줄이기 위해 **유효 모델 수(`N_eff`) 우선 가중치 탐색(`--search-weights`)**, 최대 배율 제한(`--max-weight-ratio`), 저신뢰 유령 박스 필터(`--skip-box-thr`) 지원.
  - COCO 채점 특성상 2순위 후보 삭제 시 Recall 손실을 막기 위해 클래스 무관 Post-NMS는 기본 OFF.
- **`ensemble/submissions/`**:
  - 1차 순정 YOLO 3모델(개인 최고 **LB `0.99832`**)부터 이종 Two-Stage 결합, `skip-box-thr 0.05` 노이즈 청소, 분류/좌표 분리 보정(Decoupled Refinement)까지 전 실험 제출본 보관.

---

## 간단한 사용법

```bash
# 1) 자동 가중치 탐색 + 저신뢰 박스 필터(0.05) + Test 제출 CSV 생성
.venv/bin/python ensemble/pill_wbf_ensemble.py \
  --dataset-dir ./datasets_v4 \
  --run cascade=runs_combined_v4/cascade_rcnn/<실행폴더> \
  --run 11m=runs_combined_v4/yolo11m/<실행폴더> \
  --run 26s=runs_combined_v4/yolo26s/<실행폴더> \
  --search-weights --max-weight-ratio 3.0 --skip-box-thr 0.05 \
  --make-submission

# 2) 수동 가중치 직접 지정 (예: 순정 YOLO 3모델 2:1:1)
.venv/bin/python ensemble/pill_wbf_ensemble.py \
  --dataset-dir ./datasets_v4 \
  --run 26s=runs_combined_v4/yolo26s/<실행폴더> \
  --run 11s=runs_combined_v4/yolo11s/<실행폴더> \
  --run 11m=runs_combined_v4/yolo11m/<실행폴더> \
  --weights 2 1 1 --skip-box-thr 0.0 \
  --make-submission
```

> **주의**: Two-Stage 모델(`frcnn_v2`, `cascade_rcnn`)을 포함할 때는 `--re-infer-test` 옵션을 붙이지 말고 캐시된 `submission.csv`를 재사용하며, 저신뢰 오탐 방지를 위해 `--skip-box-thr 0.05` 적용을 권장합니다.
