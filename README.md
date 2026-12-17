# `model/rcnn` — Two-Stage 알약 객체 탐지 (Faster R-CNN & 3-Stage Cascade R-CNN)

> **기준 데이터셋**: `datasets_v4` (Train 1,312 / Val 326 / Test 842, 118클래스, `split=fff1e9fe2c`, 원본 976×1280) · **공식 지표**: `mAP75–95`

이 브랜치는 One-Stage(YOLO) 모델의 동반 오차를 보완하고 AP95 경계 정밀도를 높이기 위해 구축한 **Two-Stage R-CNN 계열(Faster R-CNN / 직접 개조한 3-Stage Cascade R-CNN)** 학습 코드, 설명서, 단독 제출 CSV를 정리한 브랜치입니다.

---

## 폴더 및 파일 구성

```text
├── README.md
├── faster_rcnn/
│   ├── pill_faster_rcnn_team.py          # 팀 공통 Faster R-CNN 학습 · 다중 폴더 --compare / --report 통합 도구
│   ├── pill_faster_rcnn_v2.py            # High-IoU RoIHead + EMA + Top-3 Soup + 2-Pass Cascade 개선판
│   ├── pill_faster_rcnn_team_설명서.md    # Faster R-CNN 팀 스크립트 상세 사용 설명서
│   └── submissions/
│       └── submission_v2_50epoch_f-rcnn.csv  # Faster R-CNN 단독 제출 CSV
└── cascade_rcnn/
    ├── pill_cascade_rcnn.py              # 직접 개조한 3-Stage Cascade R-CNN (Class-Agnostic 4ch RoIHead)
    ├── README_cascade_rcnn_팀전달용.md    # 팀원 WBF 앙상블 연동 및 주의사항 안내서
    └── submissions/
        └── cascade_단독.csv              # 3-Stage Cascade R-CNN 단독 제출 CSV (conf >= 0.05)
```

---

## 주요 파일 설명

### 1. `faster_rcnn/`
- **`pill_faster_rcnn_team.py`**: 팀 공통 베이스라인 Faster R-CNN 학습 및 전체 모델 지표 비교(`--compare`), 과적합 HTML 통합 보고서·`.zip` 자동 생성(`--report`) 지원.
- **`pill_faster_rcnn_v2.py`**: ResNet50-FPN-v2 백본 + High-IoU RoIHead + EMA + Top-3 Model Soup + 추론 시 2-Pass 정밀화(`α=0.5`) 적용. Val `mAP75–95 = 0.991823`, 테스트 도메인(`project1_data` 21장) 만점(`1.0`) 달성.
- **`submissions/submission_v2_50epoch_f-rcnn.csv`**: Faster R-CNN 단독 Kaggle 제출 파일.

### 2. `cascade_rcnn/`
- **`pill_cascade_rcnn.py`**: Torchvision 기본 Faster R-CNN의 `roi_heads`를 PyTorch `nn.Module`로 직접 교체한 **3-Stage Cascade R-CNN** 구현체.
  - Stage별 IoU 문턱 `0.50 → 0.65 → 0.80`, 회귀 가중치 `10 → 20 → 30` 직렬 정밀화
  - 소표본(클래스당 ~11장) 과회귀 차단을 위한 **Class-Agnostic 4채널 공용 박스 회귀**
  - 3-Stage 분류 확률 앙상블 `(P0+P1+P2)/3` 및 `batch=1` 추론 속도 벤치마크 내장
  - Val `mAP75–95 = 0.995687` / `AP95 = 0.981455` (실패 16개) / `project1_data` 만점(`1.0`, 평균 IoU `0.9810`)
- **`README_cascade_rcnn_팀전달용.md`**: 팀원이 `cascade_rcnn` 예측 결과를 WBF 앙상블에 바로 연동할 때 참고하는 가이드.
- **`submissions/cascade_단독.csv`**: 3-Stage Cascade R-CNN 단독 제출 파일 (`conf >= 0.05`, 3,288개 / LB `0.99510`).

---

## 간단한 사용법

```bash
# 1) Faster R-CNN v2 학습
.venv/bin/python faster_rcnn/pill_faster_rcnn_v2.py \
  --dataset-dir ./datasets_v4 --epochs 60 --batch-size 4 --grad-accum 2 --device cuda:0 --out ./runs_combined_v4

# 2) 3-Stage Cascade R-CNN 학습
.venv/bin/python cascade_rcnn/pill_cascade_rcnn.py \
  --dataset-dir ./datasets_v4 --epochs 60 --patience 15 --batch-size 4 --grad-accum 2 --device cuda:0 --out ./runs_combined_v4

# 3) 전체 실험 지표 비교표 / 통합 HTML 보고서 생성
.venv/bin/python faster_rcnn/pill_faster_rcnn_team.py --compare runs_combined_v4
.venv/bin/python faster_rcnn/pill_faster_rcnn_team.py --report runs_combined runs_combined_v4
```
