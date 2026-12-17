# `model/rcnn` — Two-Stage 정밀 탐지 (Faster R-CNN · 3-Stage Cascade R-CNN)

> **기준 환경**: `datasets_v4` (118클래스, 원본 976×1280) · **공식 지표**: `mAP75–95`

One-Stage(YOLO)와 다른 아키텍처로 알약 경계 정밀도(`IoU` / `AP95`)를 극대화하기 위해 구축한 **Faster R-CNN v2** 및 **직접 개조한 3-Stage Cascade R-CNN** 학습 파이프라인입니다.

---

## 폴더 구성

| 폴더 | 주요 내용 |
| :--- | :--- |
| **`faster_rcnn/`** | 팀 공통 Faster R-CNN · 개선판 `v2` 학습 코드, 통합 비교·리포트 도구, 사용 설명서, 단독 제출 CSV |
| **`cascade_rcnn/`** | PyTorch로 직접 구현한 3-Stage Cascade R-CNN 학습 코드, 팀 WBF 연동 가이드, 단독 제출 CSV |

---

## 코드 특징

- **RoIHead 아키텍처 직접 개조**: `ResNet50-FPN-v2` 백본은 유지한 채, 1-Stage RoIHead를 **3-Stage 직렬 Cascade RoIHead(IoU 0.50 → 0.65 → 0.80)**와 **Class-Agnostic 4채널 공용 박스 회귀**로 직접 구현해 경계 오차를 단계적으로 축소 (Val `mAP75–95 = 0.9957`, `AP95` 실패 16개).
- **정밀도 최적화 기법 일괄 내장**: EMA, Top-3 Model Soup, 3-Stage 분류 확률 앙상블, `batch=1` 추론 속도 벤치마크까지 단일 스크립트 안에서 자동 실행.
- **통합 비교·보고서 및 WBF 호환**: `--compare` / `--report` 옵션으로 다중 실험 폴더의 지표와 과적합 HTML 보고서(`.zip`)를 한 번에 생성하며, WBF 앙상블과 바로 연동되는 검증 캐시·제출 CSV를 자동 출력.

---

## 빠른 실행

```bash
# Faster R-CNN v2 학습
python faster_rcnn/pill_faster_rcnn_v2.py --dataset-dir ./datasets_v4 --epochs 60 --device cuda:0

# 3-Stage Cascade R-CNN 학습
python cascade_rcnn/pill_cascade_rcnn.py --dataset-dir ./datasets_v4 --epochs 60 --device cuda:0
```
*(세부 옵션 및 연동 방법은 각 폴더 내 설명서 `.md` 참고)*
