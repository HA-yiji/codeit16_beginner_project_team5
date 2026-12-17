# `model/yolo` — One-Stage YOLO 학습 · 정밀 오류 분석 · 시각화

> **기준 데이터셋**: `datasets_v4` (Train 1,312 / Val 326 / Test 842, 118클래스, `split=fff1e9fe2c`, 원본 976×1280) · **공식 지표**: `mAP75–95`

이 브랜치는 **YOLO11 / YOLO26 정밀 학습 코드**, 픽셀 단위 **정밀 오류 분석기(6배 확대 경계 진단)**, **Matplotlib 성능·오류 시각화 차트**, 그리고 **YOLO 단독 제출 CSV**를 정리한 브랜치입니다.

---

## 폴더 및 파일 구성

```text
├── README.md
├── yolo/
│   ├── pill_yolo_combined.py             # 팀 공통 YOLO 학습 기본 스크립트 (원본 976×1280, freeze, 검증)
│   ├── pill_yolo_combined_precision.py   # AP95 정밀화 확장판 (box/dfl/cls 튜닝, cos_lr, mAP75-95 Best 저장)
│   ├── pill_yolo_combined_설명서.md       # YOLO 학습 스크립트 옵션 및 사용 설명서
│   └── submissions/                      # YOLO 단독 Kaggle 제출 CSV 모음 (4종)
│       ├── submission_baseline_1.csv
│       ├── submission_ver2_26n_original_size.csv
│       ├── submission_v4_yolo26n_origin_b8_처음학습률고정.csv
│       └── submission_v4_yolo26n_agu_freeze5_origin.csv
├── analysis/
│   ├── pill_error_analysis.py            # 모델 간 1:1 정밀 오류 분석기 (IoU 구간별·크기별·6배 확대 HTML 보고서)
│   ├── pill_error_analysis_사용법.md      # 오류 분석기 실행 옵션 안내서
│   └── generate_report_charts.py         # Matplotlib 보고서용 고해상도 차트 4종 생성 스크립트
└── visualization/
    └── charts/                           # 발표·보고서용 시각화 이미지 모음
        ├── 01_single_model_comparison.png
        ├── 02_error_analysis_and_size.png
        ├── 03_architecture_ablation_cascade.png
        ├── 04_wbf_evolution_val_vs_lb.png
        └── tech_stack_architecture.jpg
```

---

## 주요 파일 설명

### 1. `yolo/`
- **`pill_yolo_combined.py`**: 팀 공통 YOLO 학습 파이프라인. `datasets_v4` 분할 검증, 원본 직사각형 입력(`976×1280`), 공식 COCO `mAP75–95` 채점 및 `submission.csv` 자동 생성.
- **`pill_yolo_combined_precision.py`**: 고-IoU 경계 정밀화를 위해 `box/dfl/cls` 손실 가중치, `cos_lr`, `mAP75–95` 기준 Best 저장을 추가한 확장판.
  - 대표 모델 **`yolo11m_clean`** (`box=9.0, dfl=1.8, cls=0.65, cos_lr`, 노필터 + 안전 미세 증강 `scale=0.05, translate=0.02`): Val **`mAP75–95 = 0.993687`**, `AP95 = 0.9731` (실패 24개), Test 박스 `3,281개`.
- **`yolo/submissions/`**: YOLO 베이스라인 및 단일 모델(yolo26n 등, 단일 최고 LB `0.9980`) 제출 기록 CSV.

### 2. `analysis/`
- **`pill_error_analysis.py`**: 여러 모델의 `validation_predictions.json`을 비교해 IoU 구간별(`AP50~AP95`) 실패 분포, 객체 크기별(대형 ≥256px / 중형 / 소형) 실패 수, 6배 확대 경계 비교 HTML 보고서를 자동 생성.
- **`generate_report_charts.py`**: 실험 결과 지표를 Matplotlib 고해상도 PNG 차트 4종으로 자동 생성.

### 3. `visualization/charts/`
- 단일 모델 비교, 오류 원인(AP95 및 대형 객체 과회귀) 진단, Faster R-CNN v2 vs 3-Stage Cascade R-CNN 구조 변형 비교, WBF Val vs LB 진화, 프로젝트 기술 스택 아키텍처 이미지.

---

## 간단한 사용법

```bash
# 1) YOLO 정밀 학습 (예: yolo11m_clean 설정)
.venv/bin/python yolo/pill_yolo_combined_precision.py \
  --dataset-dir ./datasets_v4 --model yolo11m --image-size original \
  --epochs 100 --patience 25 --batch-size 8 --freeze 5 --seed 2026 \
  --scale 0.05 --translate 0.02 --mosaic 0 --hsv-h 0.005 --hsv-s 0.25 --hsv-v 0.2 \
  --box-loss 9.0 --dfl-loss 1.8 --cls-loss 0.65 --cos-lr --best-metric map75_95 \
  --device cuda:0 --out ./runs_combined_v4

# 2) 모델 간 정밀 오류 비교 분석 (캐시 예측 활용)
.venv/bin/python analysis/pill_error_analysis.py --expected-val 326 \
  --model 11m_clean=runs_combined_v4/yolo11m/<실행폴더> \
  --model 11l=runs_combined_v4/yolo11l/<실행폴더> \
  --use-cached-predictions

# 3) Matplotlib 시각화 차트 재생성
python3 analysis/generate_report_charts.py
```
