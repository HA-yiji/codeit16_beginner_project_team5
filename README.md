# `model/yolo` — One-Stage YOLO 통합 학습 · 정밀 오류 분석 · 시각화

> **기준 환경**: `datasets_v4` (118클래스, 원본 976×1280) · **공식 지표**: `mAP75–95`

다양한 YOLO 계열 모델의 학습·평가·제출을 단일 명령어로 자동화하고, 픽셀 단위 오류 진단과 성능 시각화 보고서까지 한 번에 추출할 수 있도록 구성한 메인 실험 브랜치입니다.

---

## 폴더 구성

| 폴더 | 주요 내용 |
| :--- | :--- |
| **`yolo/`** | YOLO 통합 학습·정밀 튜닝 스크립트(`pill_yolo_combined.py`, `precision.py`), 사용 설명서, 단독 제출 CSV 4종 |
| **`analysis/`** | 모델 간 1:1 정밀 오류 분석기(`pill_error_analysis.py`), 사용법, Matplotlib 차트 생성 스크립트 |
| **`visualization/charts/`** | 단일 모델 비교, 오류 진단, 구조 변형 비교, WBF 진화 차트 및 프로젝트 기술 스택 이미지 |

---

## 코드 특징

- **모델 버전 통합 자동화**: YOLO11, YOLO26 등 세부 버전을 따로 세팅할 필요 없이 `--model` 옵션만 지정하면 사전학습 가중치 자동 다운로드부터 원본 `976×1280` 학습, 공식 COCO 채점, Test `submission.csv` 생성까지 원스톱 실행.
- **실험 지표·설정 자동 누적 관리**: 매 실행마다 공식 `mAP75–95`, `AP95`, `Precision`, `Recall`, 하이퍼파라미터(`config.json`), 검증 예측 캐시를 체계적으로 누적 저장해 전 실험 이력을 일관되게 비교 가능.
- **시각화 보고서 일괄 추출**: 학습 곡선·과적합 진단 HTML 보고서, 틀린 알약을 6배 확대해 비교하는 정밀 오류 분석 보고서, 발표용 Matplotlib 차트까지 명령어 한 번으로 자동 생성.

---

## 빠른 실행

```bash
# YOLO 통합 학습 (모델명만 바꿔서 바로 실행)
python yolo/pill_yolo_combined_precision.py --dataset-dir ./datasets_v4 --model yolo11m --image-size original --epochs 100 --device cuda:0

# 모델 간 정밀 오류 분석 및 HTML 보고서 추출
python analysis/pill_error_analysis.py --expected-val 326 --model A=<실행폴더A> --model B=<실행폴더B> --use-cached-predictions
```
*(세부 옵션은 `yolo/`·`analysis/` 내 설명서 `.md` 참고)*
