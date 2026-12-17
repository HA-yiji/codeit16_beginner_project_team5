# `model/ensemble` — 다중 모델 WBF 앙상블 및 제출 CSV

> **한 줄 요약**: 여러 모델의 예측 박스를 가중 평균해 1~3px 오차를 줄이는 **WBF(Weighted Boxes Fusion) 앙상블 코드**와 단계별 **Kaggle 제출 CSV 7종**을 모은 브랜치입니다.

### 이런 분께 추천합니다
- 학습 완료된 **여러 모델(YOLO · R-CNN)의 결과를 합쳐 점수를 올리고 싶을 때**
- **GPU 재추론 없이 수 초 만에** 가중치 조합을 탐색하고 제출 `submission.csv`를 만들고 싶을 때

---

## 폴더 구성

| 경로 | 들어있는 내용 |
| :--- | :--- |
| **`ensemble/pill_wbf_ensemble.py`** | 다중 모델 가중치 자동 탐색(`--search-weights`) 및 Test 제출 CSV 생성기 |
| **`ensemble/submissions/`** | 순정 YOLO WBF(**최고 LB `0.99832`**), 이종 WBF, 좌표 보정 등 실험별 제출 CSV 7종 |

---

## 장점 vs 단점

- **장점**
  - **AP95 실패 대폭 감축**: 단일 모델(24~33실패)의 1~3px 편차를 상쇄해 실패를 **12~14개**까지 줄이고 개인 최고 LB **`0.99832`** 달성.
  - **초고속 실행**: 저장된 예측 캐시를 재사용해 GPU 없이 몇 초 만에 최적 비율 탐색 및 CSV 생성.
- **단점**
  - **검증 과적합 주의**: Val(326장)에만 맞춘 극단적 가중치는 Test LB를 오히려 떨어뜨릴 수 있음(`--max-weight-ratio 3.0` 권장).
  - **이종 노이즈 주의**: Two-Stage 모델 혼합 시 저신뢰 박스가 많으면 LB가 하락하므로 **`--skip-box-thr 0.05`** 필터링 필수.

---

## 빠른 실행

```bash
# 3개 모델 WBF 자동 가중치 탐색 + 제출 CSV 생성
python ensemble/pill_wbf_ensemble.py \
  --dataset-dir ./datasets_v4 \
  --run m1=<실행폴더1> --run m2=<실행폴더2> --run m3=<실행폴더3> \
  --search-weights --max-weight-ratio 3.0 --skip-box-thr 0.05 --make-submission
```
