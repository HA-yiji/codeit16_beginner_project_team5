# 🔬 `model/rcnn` — Two-Stage 정밀 탐지 (Faster R-CNN · 3-Stage Cascade R-CNN)

> 📌 **기준 환경**: `datasets_v4` (118클래스, 원본 976×1280) · **공식 지표**: `mAP75–95`

YOLO와는 다른 방식(Two-Stage)으로 알약 테두리를 1~2px 단위까지 더 정밀하게 잡아내는 브랜치예요. **Faster R-CNN v2**와 직접 구조를 개조한 **3-Stage Cascade R-CNN** 코드를 한곳에 모아두었어요.

---

## 📁 폴더 구성

| 폴더 | 어떤 파일이 들어있나요? |
| :--- | :--- |
| **`faster_rcnn/`** | 팀 공통 Faster R-CNN과 개선판 `v2` 학습 코드, 통합 비교·리포트 도구, 사용 설명서, 단독 제출 CSV |
| **`cascade_rcnn/`** | PyTorch로 직접 개조한 3-Stage Cascade R-CNN 코드, 팀 WBF 연동 가이드, 단독 제출 CSV |

---

## ✨ 코드 특징

- 🎯 **RoIHead 구조를 3단계로 직접 개조했어요**
  `ResNet50-FPN-v2` 백본은 그대로 두고, 박스를 다듬는 헤드만 **3-Stage 직렬 Cascade(IoU 0.50 → 0.65 → 0.80)**와 **공용 4채널 회귀**로 직접 갈아끼웠어요. 한 번에 못 줄이는 미세 오차를 3번 나눠 깎아내면서 Val `mAP75–95 = 0.9957`, `AP95` 실패 16개까지 끌어올렸어요.
- ⚙️ **성능을 끌어올리는 기법을 한 파일에 다 담았어요**
  EMA, Top-3 Model Soup, 3-Stage 분류 확률 앙상블, `batch=1` 추론 속도 측정까지 따로 설정할 필요 없이 학습 스크립트 하나로 자동 실행돼요.
- 🔗 **실험 비교부터 WBF 연동까지 자연스럽게 이어져요**
  `--compare`와 `--report` 옵션만 주면 여러 실험 폴더의 지표와 과적합 HTML 보고서(`.zip`)를 한 번에 뽑아주고, WBF 앙상블에 바로 쓸 수 있는 검증 캐시와 제출 CSV도 자동으로 만들어져요.

---

## ⚡ 빠른 실행

```bash
# Faster R-CNN v2 학습
python faster_rcnn/pill_faster_rcnn_v2.py --dataset-dir ./datasets_v4 --epochs 60 --device cuda:0

# 3-Stage Cascade R-CNN 학습
python cascade_rcnn/pill_cascade_rcnn.py --dataset-dir ./datasets_v4 --epochs 60 --device cuda:0
```
*(자세한 옵션은 각 폴더 안의 설명서 `.md`에서 확인할 수 있어요.)*
