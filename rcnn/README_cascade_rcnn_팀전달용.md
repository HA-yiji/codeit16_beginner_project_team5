# 3-Stage Cascade R-CNN 전달 파일 사용설명서 (WBF 앙상블용)

## 1. 모델 개요
- **모델 구조**: ResNet50-FPN-v2 백본 + 직접 구현한 **3-Stage Cascade RoIHead** (IoU 0.50 → 0.65 → 0.80, Class-Agnostic 4채널 박스 회귀)
- **학습 데이터**: `datasets_v4` (Train 1,312장 / Val 326장 / Test 842장, 118클래스, `split_id=fff1e9fe2c`, 원본 976×1280 무손실 입력)
- **검증 성능 (Val 326장)**: `mAP75–95 = 0.995687` / `AP95 = 0.981455` (실패 16개) / `평균 IoU = 0.979595` / `project1_data 21장 만점(1.0)`

---

## 2. 압축 파일 구성 (무엇이 들어있나요?)
압축을 풀면 `cascade_rcnn_20261216T050244922869Z/` 폴더와 `pill_cascade_rcnn.py` 파일이 나옵니다.

| 파일명 | 역할 |
| :--- | :--- |
| `submission.csv` | **Test 842장 예측 결과** (확신도 0.001 이상 전체, 총 8,605개 — 저신뢰 박스 포함) |
| `submission_conf005.csv` | **Test 842장 예측 결과 (추천)** (확신도 0.05 이상 필터링, 총 3,288개 — 유령 박스 제거본) |
| `validation_predictions.json` | Val 326장 예측 결과 (WBF 가중치 탐색·검증용) |
| `best_cascade_rcnn.pt` | 학습 완료된 최고 가중치 (`single_ep39_ema`, 커스텀 구조라 일반 YOLO/Torchvision 기본 코드로는 로드 불가) |
| `config.json`, `metrics.json`, `class_map.json`, `submission_info.json` | 데이터셋·분할·해시 검증용 메타데이터 |
| `pill_cascade_rcnn.py` | 모델 아키텍처 정의 및 단독 추론용 코드 (직접 재추론이 필요할 때만 사용) |

---

## 3. WBF 앙상블에 바로 쓰는 방법 (GPU 재추론 불필요!)

이미 Test 842장 예측 파일(`submission.csv`, `submission_conf005.csv`)이 들어 있으므로 **`.pt` 파일로 다시 추론할 필요 없이 CSV만 바로 WBF에 합치시면 됩니다.**

### 방법 A. 팀원 본인만의 WBF 코드로 CSV끼리 합칠 때 (가장 쉬움)
- 대회 표준 컬럼 형식(`annotation_id, image_id, category_id, bbox_x, bbox_y, bbox_w, bbox_h, score`)입니다.
- **`submission_conf005.csv`**(3,288개)를 다른 모델의 `submission.csv`들과 함께 WBF 입력으로 넣으세요.
- 만약 `submission.csv`(8,605개)를 쓰신다면 WBF 설정에서 **최소 확신도 필터(`skip_box_thr >= 0.05`)**를 꼭 걸어주세요.

### 방법 B. 팀 공통 `pill_wbf_ensemble.py`로 합칠 때
- 압축을 푼 `cascade_rcnn_20261216T050244922869Z` 폴더를 `--run` 인자로 넘기면 됩니다:
  ```bash
  --run cascade=/압축푼경로/cascade_rcnn_20261216T050244922869Z --skip-box-thr 0.05
  ```
- **주의사항 (팀원 AI에게 같이 전달)**:
  1. `--re-infer-test` 옵션은 YOLO 전용이므로 붙이지 마세요 (이미 검증된 `submission.csv`를 자동 재사용합니다).
  2. `metrics.json` 안의 `best_weights_path`가 원본 PC 경로(`/home/psh/...`)로 적혀 있어 경로 에러가 나면, 압축 푼 폴더 안의 `best_cascade_rcnn.pt` 경로로만 바꿔주시면 바로 동작합니다.

---

## 4. 실전 앙상블 시 꼭 참고할 주의사항 (실측 LB 기반)
1. **저신뢰 박스 필터링 필수**: `submission.csv` 원본(8,605개)에는 확신도 0.05 미만 유령 박스가 약 5,300개 포함돼 있습니다. 필터 없이 합치면 LB가 하락하니 반드시 **`submission_conf005.csv`** 또는 **`skip_box_thr=0.05` 이상**을 사용하세요.
2. **가중치는 낮게(보조용) 테스트 권장**:
   - 이 모델은 Val에서는 역대 1위(`0.9957`)로 박스 위치 밀착도가 매우 높지만, Test 842장에서 YOLO 대비 일부 클래스 오분류 및 도메인 편향이 확인되어 단독 LB `0.99510`, 높은 비중(47%) WBF LB `0.99729`로 하락한 이력이 있습니다.
   - 따라서 메인(YOLO 등) 모델의 보조 역할로 **낮은 가중치(예: 전체의 10~25% 수준)**부터 테스트해 보시거나, 팀 최고 조합에 추가했을 때 LB가 오르는지 비교 후 채택하시는 것을 권장합니다.
