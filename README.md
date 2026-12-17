# `model/yolo` — One-Stage YOLO 학습 · 오류 분석 · 시각화

> **한 줄 요약**: 빠르고 안정적인 **YOLO11 / YOLO26 학습 코드**, 틀린 알약을 6배 확대해 진단하는 **오류 분석기**, 그리고 **발표용 시각화 차트**가 모여 있는 메인 실험 브랜치입니다.

### 이런 분께 추천합니다
- **빠르고 안정적인 베이스라인/주력 YOLO 모델**을 바로 학습하고 싶을 때
- 모델이 **어느 구간(AP95)·어떤 크기의 알약에서 틀리는지** 정밀 분석·시각화하고 싶을 때

---

## 폴더 구성

| 폴더 | 들어있는 내용 |
| :--- | :--- |
| **`yolo/`** | YOLO 기본/정밀 학습 코드(`pill_yolo_combined.py`, `precision.py`), 설명서, 단독 제출 CSV 4종 |
| **`analysis/`** | 모델 간 1:1 정밀 오류 분석기(`pill_error_analysis.py`), Matplotlib 차트 생성 코드 |
| **`visualization/charts/`** | 단일 모델 비교, 오류 진단, 구조 변형 비교, WBF 진화 차트 및 기술 스택 이미지 |

---

## 장점 vs 단점

- **장점**
  - **빠른 속도와 높은 Test 안정성**: 학습 30분~1.5시간, 노이즈 박스가 적고 Test 일반화가 가장 안정적(`yolo11m_clean` Val `0.9937`, `yolo26n` 단독 LB `0.9980`).
  - **분석 도구 완비**: 오류 분석기와 차트 스크립트가 포함돼 성능 개선 근거를 바로 시각화 가능.
- **단점**
  - **단일 모델 AP95 한계**: 1~3px 미세 경계 오차(실패 24~33개)가 남아 최고점을 내려면 WBF 앙상블이 필요함.
  - **대형 모델 과회귀 주의**: `yolo11l`처럼 모델과 박스 손실을 과도하게 키우면 대형 알약 AP95가 오히려 하락함.

---

## 빠른 실행

```bash
# YOLO 정밀 학습 (예: yolo11m)
python yolo/pill_yolo_combined_precision.py --dataset-dir ./datasets_v4 --model yolo11m --image-size original --epochs 100 --device cuda:0

# 모델 간 오류 비교 분석
python analysis/pill_error_analysis.py --expected-val 326 --model A=<실행폴더A> --model B=<실행폴더B> --use-cached-predictions
```
*(상세 옵션은 `yolo/`·`analysis/` 안의 설명서 `.md` 참고)*
