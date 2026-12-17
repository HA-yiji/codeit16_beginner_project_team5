# `model/ensemble` — 다중 모델 WBF 앙상블 파이프라인

> **기준 환경**: `datasets_v4` (Val 326장 · Test 842장, 118클래스) · **공식 지표**: `mAP75–95`

서로 다른 아키텍처(YOLO11 · YOLO26 · Faster R-CNN · Cascade R-CNN)의 예측 박스를 정밀 융합해 `AP95` 경계 오차를 최소화하는 **WBF(Weighted Boxes Fusion) 앙상블 코드**와 단계별 **Kaggle 제출 CSV** 모음입니다.

---

## 폴더 구성

| 경로 | 주요 내용 |
| :--- | :--- |
| **`ensemble/pill_wbf_ensemble.py`** | 다중 모델 WBF 가중치 자동 탐색, 검증 채점 및 Test `submission.csv` 생성 스크립트 |
| **`ensemble/submissions/`** | 순정 YOLO WBF(최고 LB `0.99832`), 이종 WBF, 좌표 보정 등 단계별 앙상블 제출 CSV 7종 |

---

## 코드 특징

- **GPU 재추론 없는 초고속 앙상블**: 완료된 모델의 `validation_predictions.json`과 `submission.csv`를 SHA256 해시 검증 후 재사용해, 추가 추론 없이 수 초 만에 다중 모델 결합 및 최종 제출 파일 생성.
- **과적합 방지 가중치 자동 탐색**: `--search-weights` 실행 시 단순 점수뿐 아니라 유효 모델 수(`N_eff`)와 최대 배율 제한(`--max-weight-ratio`)을 함께 고려해 균형 잡힌 최적 비율을 자동 선정.
- **이종 모델 통합 및 노이즈 제어**: One-Stage(YOLO)와 Two-Stage(R-CNN) 예측을 동일 파이프라인에서 바로 융합하며, `--skip-box-thr` 옵션으로 저신뢰 오탐 박스를 정밀하게 필터링.

---

## 빠른 실행

```bash
# 다중 모델 WBF 가중치 자동 탐색 + Test 제출 CSV 생성
python ensemble/pill_wbf_ensemble.py \
  --dataset-dir ./datasets_v4 \
  --run m1=<실행폴더1> --run m2=<실행폴더2> --run m3=<실행폴더3> \
  --search-weights --max-weight-ratio 3.0 --skip-box-thr 0.05 --make-submission
```
