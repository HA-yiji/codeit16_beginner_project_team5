# `model/rcnn` — Two-Stage 정밀 탐지 (Faster R-CNN · Cascade R-CNN)

> **한 줄 요약**: YOLO와 다른 구조(Two-Stage)로 알약 경계를 더 정밀하게 맞추기 위해 만든 **Faster R-CNN v2**와 **직접 개조한 3-Stage Cascade R-CNN** 코드 모음입니다.

### 이런 분께 추천합니다
- YOLO 외에 **다른 아키텍처(Two-Stage) 모델**이 필요할 때
- **박스 위치 정밀도(IoU / AP95)** 개선용 앙상블 재료나 **RoIHead 구조 변형 코드**를 참고하고 싶을 때

---

## 폴더 구성

| 폴더 | 들어있는 내용 |
| :--- | :--- |
| **`faster_rcnn/`** | 기본·개선판 Faster R-CNN 학습 코드(`pill_faster_rcnn_team.py`, `v2.py`), 사용법, 단독 제출 CSV |
| **`cascade_rcnn/`** | 3-Stage Cascade RoIHead 직접 구현 코드(`pill_cascade_rcnn.py`), 팀 연동 가이드, 단독 제출 CSV |

---

## 장점 vs 단점

- **장점**
  - **경계 정밀도 최강**: Cascade R-CNN 기준 Val `mAP75–95 = 0.9957`, `AP95` 실패 16개로 단일 모델 중 가장 정확함.
  - **다양성 확보**: YOLO(1-Stage)와 구조가 달라 이종 앙상블 재료로 활용 가능.
- **단점**
  - **학습·추론이 느림**: GPU 기준 학습 약 4~5시간, 추론 ~100ms/장.
  - **Test 일반화·노이즈 주의**: 소표본(118클래스) 환경에서 Test 분류 오탐 및 저신뢰 박스가 많아, 단독 제출(`LB 0.9951`)보다 **필터링(`conf >= 0.05`) 후 보조 모델로 활용** 권장.

---

## 빠른 실행

```bash
# Faster R-CNN v2 학습
python faster_rcnn/pill_faster_rcnn_v2.py --dataset-dir ./datasets_v4 --epochs 60 --device cuda:0

# 3-Stage Cascade R-CNN 학습
python cascade_rcnn/pill_cascade_rcnn.py --dataset-dir ./datasets_v4 --epochs 60 --device cuda:0
```
*(상세 옵션은 각 폴더 안의 설명서 `.md` 참고)*
