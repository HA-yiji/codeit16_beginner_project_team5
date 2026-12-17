# 🧩 `model/ensemble` — 다중 모델 WBF 앙상블 파이프라인

> 📌 **기준 환경**: `datasets_v4` (Val 326장 · Test 842장, 118클래스) · **공식 지표**: `mAP75–95`

서로 다른 모델(YOLO11 · YOLO26 · Faster R-CNN · Cascade R-CNN)의 예측 박스를 정밀하게 합쳐 `AP95` 오차를 줄이는 **WBF 앙상블 코드**와 단계별 **Kaggle 제출 CSV**를 모아둔 브랜치예요.

---

## 📁 폴더 구성

| 경로 | 어떤 파일이 들어있나요? |
| :--- | :--- |
| **`ensemble/pill_wbf_ensemble.py`** | 다중 모델 가중치 자동 탐색, 검증 채점, Test `submission.csv` 생성 스크립트 |
| **`ensemble/submissions/`** | 순정 YOLO WBF(최고 LB `0.99832`), 이종 WBF, 좌표 보정 등 단계별 제출 CSV 7종 |

---

## ✨ 코드 특징

- ⚡ **GPU로 다시 추론하지 않아도 몇 초 만에 끝나요**
  이미 끝난 모델의 검증 예측 캐시와 `submission.csv`를 SHA256 해시로 검증한 뒤 그대로 재사용해요. 무거운 재추론 없이 수 초 만에 앙상블 점수를 확인하고 최종 제출 파일까지 뽑을 수 있어요.
- 🎯 **과적합을 막아주는 가중치 자동 탐색을 지원해요**
  `--search-weights`를 켜면 단순 검증 점수만 쫓지 않고, 유효 모델 수(`N_eff`)와 최대 배율 제한(`--max-weight-ratio`)까지 함께 계산해 한 모델에 쏠리지 않는 균형 잡힌 비율을 찾아줘요.
- 🔀 **서로 다른 아키텍처도 깔끔하게 하나로 합쳐요**
  One-Stage(YOLO)와 Two-Stage(R-CNN) 결과를 같은 파이프라인에서 바로 융합할 수 있고, `--skip-box-thr` 옵션으로 불필요한 저신뢰 오탐 박스도 손쉽게 걸러낼 수 있어요.

---

## ⚡ 빠른 실행

```bash
# 다중 모델 가중치 자동 탐색 + Test 제출 CSV 생성
python ensemble/pill_wbf_ensemble.py \
  --dataset-dir ./datasets_v4 \
  --run m1=<실행폴더1> --run m2=<실행폴더2> --run m3=<실행폴더3> \
  --search-weights --max-weight-ratio 3.0 --skip-box-thr 0.05 --make-submission
```
