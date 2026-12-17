# 알약 객체 탐지 · 정밀 오류 분석기 사용법

- 실행 파일: `pill_error_analysis.py`
- 프로젝트 기준 데이터셋: `./datasets_v4`
- 현재 검증 데이터: 326장, 정답 객체 1,214개, 118종
- 프로젝트 실행 환경: Ubuntu 26.04 / 기존 `.venv` / RTX 3060 12GB
- **팀 공식 모델 선택·정렬·클래스 우선순위·Oracle 판단 지표: mAP75–95**

> 이 문서는 현재 수정본 `pill_error_analysis.py`의 사용법을 기준으로 작성했다. 예시 명령은 프로젝트 루트 `~/바탕화면/codeit_project`에서 실행한다.

---

## 01. 프로그램의 목적과 안전 범위

이 프로그램은 검증 데이터에서 모델의 탐지 오류와 경계 상자 위치 오차를 분석한다. 특히 알약의 종류는 맞지만 경계 상자가 조금 어긋나는 문제, 높은 IoU 기준에서 점수가 떨어지는 문제, 특정 클래스나 사진에 오류가 집중되는 문제를 조사한다.

프로그램이 사용하는 데이터는 다음과 같다.

- `datasets_v4`의 `val` 사진 및 정답 라벨
- 선택한 학습 실행의 `best.pt`와 설정·평가 기록
- 선택적으로 저장된 `validation_predictions.json`

프로그램은 학습을 수행하지 않으며, 학습 데이터·모델 가중치·기존 Kaggle 제출 파일을 수정하지 않는다. 테스트 데이터의 정답을 읽거나 사용하지 않고 검증 데이터만 분석한다. Oracle은 검증 정답 좌표를 이용하는 진단용 가상 채점이며 실제 모델이나 제출 파일을 변경하지 않는다.

## 02. 설치 및 교체

1. 현재 `pill_error_analysis.py`를 별도 위치에 백업한다.
2. 새 `pill_error_analysis.py`로 교체한다.
3. 프로젝트 루트에서 기존 가상환경을 사용한다.

```bash
.venv/bin/python pill_error_analysis.py --self-test
```

별도 CUDA·드라이버 설정을 변경할 필요는 없다. 프로그램은 기존 프로젝트 환경의 Pillow, PyYAML, PyTorch/Ultralytics 또는 Torchvision, `pycocotools`, matplotlib을 사용한다.

- `pycocotools`가 있으면 COCO AP·IoU별 실제 매칭·Oracle 채점을 수행한다.
- `pycocotools`가 없으면 COCO AP와 Oracle은 계산할 수 없다. 픽셀 분석은 별도 IoU 0.50 진단 매칭으로 계속할 수 있으며, COCO 관련 값은 미계산으로 표시된다.
- matplotlib이 없거나 차트 생성에 실패하면 차트가 빠질 수 있지만, 가능한 표·CSV·확대 PNG는 보존한다.
- `--self-test`는 합성 데이터로 내부 기능을 검사한다. 실제 알약 데이터와 RTX 3060에서의 전체 실행을 검증하는 것은 아니다.

## 03. 가장 먼저 실행할 명령

### 3-1. 분석 가능한 실험 목록과 mAP75–95 순위 확인

```bash
.venv/bin/python pill_error_analysis.py \
  --dataset-dir ./datasets_v4 \
  --expected-val 326 \
  --runs-dir ./runs_combined_v4 \
  --list-models
```

이 명령은 데이터셋·분할·클래스 번호표를 검사한 뒤, 분석 가능한 완료 실험을 **팀 공식 기준인 mAP75–95 내림차순**으로 출력한다. 모델 추론이나 보고서 생성은 하지 않는다.

자동 목록에 포함되려면 해당 실행의 `config.json`과 `metrics.json`이 현재 데이터셋 및 분할과 일치해야 하고, `metrics.json`에 유효한 `map75_95` 값이 있어야 하며, 해당 실행의 최고 가중치 파일도 있어야 한다. mAP75–95 기록이 없거나 데이터 출처가 맞지 않는 실행은 제외 사유와 함께 표시된다.

### 3-2. 현재 최고점 기준 모델 하나 분석

현재 기준 모델의 실행 폴더를 직접 지정하는 예시다.

```bash
.venv/bin/python pill_error_analysis.py \
  --dataset-dir ./datasets_v4 \
  --expected-val 326 \
  --model baseline=runs_combined_v4/yolo26n/yolo26n_20261211T074717131451Z \
  --use-cached-predictions \
  --out ./error_analysis_v4
```

`baseline=`은 보고서에 표시할 모델 별칭이다. 다른 모델을 분석할 때는 실행 폴더 경로를 바꾼다.

`--use-cached-predictions`를 지정하면 실행 폴더의 `validation_predictions.json`을 재사용하므로 GPU 재추론을 하지 않는다. 프로그램은 현재 데이터·분할 ID, 예측 출처 기록, `best.pt`의 SHA256을 확인한다. 캐시가 없거나 가중치 해시가 맞지 않으면 중단하며, 몰래 재추론으로 전환하지 않는다.

## 04. 여러 실험 비교

### 4-1. 동일 모델의 여러 학습 실험 모두 비교

동일한 YOLO26n으로 Freeze·증강·해상도 등을 달리한 실험을 모두 비교하려면 `--all-runs`를 사용한다.

```bash
.venv/bin/python pill_error_analysis.py \
  --dataset-dir ./datasets_v4 \
  --expected-val 326 \
  --runs-dir ./runs_combined_v4 \
  --all-runs \
  --use-cached-predictions \
  --out ./error_analysis_v4
```

현재 데이터셋과 분할이 확인되고 mAP75–95 기록 및 최고 가중치가 있는 완료 실험을 각각 분석한다. `--use-cached-predictions`를 사용하려면 **선택된 모든 실험**에 유효한 저장 예측 파일이 있어야 한다. 하나라도 캐시가 없거나 SHA256이 맞지 않으면 해당 실행이 자동으로 재추론되는 것이 아니라 분석이 중단된다.

### 4-2. 모델 이름별 최고 실험만 비교

```bash
.venv/bin/python pill_error_analysis.py \
  --dataset-dir ./datasets_v4 \
  --expected-val 326 \
  --runs-dir ./runs_combined_v4 \
  --all-models \
  --use-cached-predictions \
  --out ./error_analysis_v4
```

`--all-models`는 모델 이름별 최고 실행 하나만 선택한다. 따라서 여러 실험의 이름이 모두 `yolo26n`이면 yolo26n 하나만 선택된다. 같은 모델 이름의 여러 실험을 전부 비교하려면 `--all-runs`를 사용한다.

### 4-3. 원하는 실행만 직접 지정

```bash
.venv/bin/python pill_error_analysis.py \
  --dataset-dir ./datasets_v4 \
  --expected-val 326 \
  --model weak_aug=runs_combined_v4/yolo26n/실행폴더_A \
  --model freeze0=runs_combined_v4/yolo26n/실행폴더_B \
  --model size960=runs_combined_v4/yolo26n/실행폴더_C \
  --use-cached-predictions \
  --out ./error_analysis_v4
```

여러 모델을 직접 지정할 때는 `--model 별칭=실행폴더`를 반복한다. 별칭은 서로 달라야 한다. 비교 대상들은 동일한 데이터셋·분할·클래스 번호표를 사용해야 한다.

## 05. 저장 예측이 없을 때

저장 예측 캐시를 사용하지 않으면 선택한 `best.pt`를 불러와 검증 사진을 다시 추론한다.

```bash
.venv/bin/python pill_error_analysis.py \
  --dataset-dir ./datasets_v4 \
  --expected-val 326 \
  --runs-dir ./runs_combined_v4 \
  --all-runs \
  --device cuda:0 \
  --out ./error_analysis_v4
```

이 경우 GPU 추론이 수행된다. 입력 해상도·기본 신뢰도 하한 등은 해당 실행의 저장 설정을 사용한다. `--batch-size`는 분석 추론 배치만 바꾸며, `--image-size`는 저장 설정이 없는 단독 YOLO `.pt` 파일 등에 사용한다. 저장된 예측을 재사용하는 경우에는 배치·해상도·후처리 옵션을 변경할 수 없다.

## 06. 팀 평가 기준: mAP75–95

이 수정본은 mAP50–95를 삭제하지 않고 참고 지표로 유지한다. 팀 공식 판단 기준을 mAP75–95로 통일했다.

| 사용 목적 | 기준 |
|---|---|
| 실험 목록 순위 및 자동 모델 선택 | mAP75–95 |
| 클래스별 개선 우선순위 정렬 | mAP75–95가 낮은 클래스 우선 |
| 클래스별 점수 손실 기여도 | mAP75–95 기준 기여도 계산 |
| 클래스별 성능 그래프 | mAP75–95 및 AP95 표시 |
| Oracle 가상 위치 교정의 실제/가상 점수 비교 | mAP75–95 |
| 보고서 모델 비교표 | mAP50–95, mAP75–95, mAP50 모두 표시 |
| 저장된 학습 결과와 재평가 결과의 기존 일치성 확인 | mAP50–95 |

mAP75–95는 IoU 0.75, 0.80, 0.85, 0.90, 0.95에서 계산한 AP의 평균이다. AP95는 이 다섯 기준 중 가장 엄격한 한 기준이며 mAP75–95 전체와 같은 값은 아니다.

mAP50–95는 참고 및 기존 결과와의 재현성 비교를 위해 계속 계산한다. `metrics.json`의 저장 mAP50–95와 재평가 mAP50–95가 다르면 경고가 출력된다. 이 일치성 검사는 모델 선택 기준을 뜻하지 않는다.

## 07. 분석 결과를 읽는 순서

보고서 `index.html`을 열고 아래 순서로 확인한다.

1. **모델별 비교**: 각 모델의 mAP75–95를 먼저 비교한다. mAP50–95와 mAP50도 함께 표시되지만 공식 순위 판단은 mAP75–95를 사용한다.
2. **모델별 전체 GT 정밀도**: 전체 정답 객체 수, IoU50 매칭 수, 미매칭 수, 최대 경계 오차 중앙값·P95, 고정 상자 IoU 0.95 미달 수, COCO95 FN을 확인한다.
3. **실제 COCO IoU별 AP**: `ap_by_iou.csv` 또는 보고서의 IoU별 표·그래프에서 AP가 어느 IoU부터 낮아지는지 본다. 높은 IoU에서만 하락하면 위치 정밀도 문제를 우선 조사할 근거가 된다. 다만 분류, 미탐지, 오탐지, 신뢰도 순위도 AP에 영향을 줄 수 있으므로 위치 문제라고 바로 단정하지 않는다.
4. **픽셀 오차 분포와 경계별 방향 편향**: 1~2픽셀 구간에 객체가 얼마나 있는지 확인한다. x1/x2/y1/y2 오차의 부호와 크기를 비교해 상자가 한 방향으로 이동하거나 너비·높이가 반복해서 커지는 패턴이 있는지 조사한다.
5. **클래스별 개선 우선순위**: mAP75–95가 낮은 클래스부터 확인한다. `mAP75–95 손실 기여`는 전체 mAP75–95 하락에 대한 클래스별 평균 기여를 나타내는 값이지, 개별 객체 하나의 정확한 손실량은 아니다. GT 객체 수가 적은 클래스는 점수 변동에 특히 주의한다.
6. **Oracle 가상 위치 교정**: COCO IoU50에서 같은 클래스로 매칭된 예측 상자의 좌표만 정답 좌표로 바꿔 mAP75–95를 다시 계산한다. 클래스·신뢰도·예측 개수는 유지한다. 실제 달성 점수나 실제 모델 성능이 아니라 위치 교정 개입의 진단 결과다.
7. **픽셀 확대 PNG**: 초록 실선은 정답 상자(GT), 분홍 점선은 예측 상자다. 원본 크롭과 네 경계를 확대해 실제 라벨과 예측 중 어느 쪽이 어긋났는지 사람이 확인한다.
8. **오탐·공통 오류**: 여러 모델이 같은 객체에서 비슷하게 틀리면 정답 라벨 검토 후보로 삼는다. 여러 모델의 공통 오류만으로 라벨 오류가 증명되는 것은 아니다.

### 서로 다른 세 가지 오류 분석 기준

| 분석 | 기본 기준 | 의미 |
|---|---|---|
| 기존 객체 오류 진단 | `--conf 0.25`, `--match-iou 0.50`, `--iou 0.95` | 분류·위치·미탐지·추가 예측을 진단하는 기준 |
| 픽셀 위치 분석 | 저장된 예측 중 COCO IoU50에서 매칭된 같은 클래스 예측 | 그 예측 하나의 네 경계·중심·너비·높이 오차를 측정 |
| COCO AP/TP/FP/FN | 원래 추론 신뢰도 하한 이후의 저장된 전체 예측, IoU 0.50~0.95 | 실제 COCO 평가 규칙으로 AP와 매칭을 계산 |

`--conf 0.25`는 기존 오류 진단에 쓰이며 COCO AP 계산의 예측 제거 기준이 아니다. 따라서 `--conf` 기준 미탐지와 COCO FN을 같은 의미로 해석하면 안 된다.

픽셀 오차는 `예측 좌표 - 정답 좌표`로 계산하며 소수 픽셀을 유지한다. x 좌표 오차가 양수면 오른쪽, y 좌표 오차가 양수면 아래쪽이다. 미매칭 객체의 픽셀 오차는 0으로 채우지 않고 미측정으로 남긴다. `--pixel-tolerance`는 픽셀 오차를 분류하는 기준이며 COCO IoU나 AP 기준을 변경하지 않는다.

## 08. 주요 결과 파일

일반 분석 실행은 `--out` 아래에 UTC 실행 시각을 이름으로 하는 새 폴더를 만든다. 기존 보고서를 덮어쓰지 않는다.

```text
error_analysis_v4/
└── <실행시각>/
    ├── index.html
    ├── summary.json
    ├── diagnosis.json
    ├── dataset_audit.json
    ├── image_summary.csv
    ├── object_errors.csv
    ├── common_objects.csv
    ├── pairwise.csv
    ├── model_01/
    │   └── predictions.json
    ├── precision/
    │   ├── object_geometry.csv
    │   ├── model_geometry.csv
    │   ├── pixel_error_distribution.csv
    │   ├── edge_bias.csv
    │   ├── ap_by_iou.csv
    │   ├── coco_fp50_95.csv
    │   ├── class_geometry_ap.csv
    │   ├── size_geometry.csv
    │   ├── image_geometry.csv
    │   ├── pairwise_geometry.csv
    │   ├── paired_objects.csv
    │   ├── shared_geometry_candidates.csv
    │   ├── precision_summary.json
    │   └── zoom/*.png
    ├── precision_charts/
    └── <오류 사진 시각화 폴더>
```

| 파일 | 내용 |
|---|---|
| `model_geometry.csv` | 모델별 전체 객체의 픽셀 위치 오차 요약 |
| `object_geometry.csv` | 각 정답 객체의 원본 좌표, 예측 좌표, IoU와 픽셀 오차 |
| `ap_by_iou.csv` | IoU별 AP와 전체 저장 예측 기준 TP/FP/FN |
| `edge_bias.csv` | 네 경계별 방향 오차 및 절대 오차 통계 |
| `pixel_error_distribution.csv` | 최대 경계 오차 구간별 객체 수 |
| `class_geometry_ap.csv` | 클래스별 픽셀 오차, mAP50–95, mAP75–95, 두 지표의 손실 기여도 및 AP/FN |
| `coco_fp50_95.csv` | COCO IoU50/95 기준 FP와 신뢰도 순위 정보 |
| `size_geometry.csv` | 객체 크기별 위치 오차 |
| `image_geometry.csv` | 사진별 위치 오차 |
| `pairwise_geometry.csv`, `paired_objects.csv` | 두 모델이 같은 정답 객체에서 보인 차이 |
| `shared_geometry_candidates.csv` | 여러 모델에서 공통으로 관찰된 위치 오류 후보 |
| `precision_summary.json` | 정밀 분석 요약과 계산 가능 여부, Oracle 결과 |
| `zoom/*.png` | 원본 알약 크롭 및 경계 확대 이미지 |

`--precision-top 60`은 HTML에 표시할 확대 PNG 후보 수만 제한한다. CSV 수치 분석은 전체 정답 객체를 대상으로 한다. `--precision-top 0`이면 모든 후보의 확대 PNG를 만든다.

완료 후 같은 실행 폴더에 `<실행시각>.zip`이 생성된다. HTML만 따로 옮기지 말고 ZIP 전체를 옮겨 압축을 풀어 `index.html`을 연다. 그래야 연결된 이미지·CSV·JSON이 누락되지 않는다.

## 09. 자주 사용하는 옵션

| 옵션 | 설명 |
|---|---|
| `--dataset-dir ./datasets_v4` | 분석할 데이터셋 지정 |
| `--expected-val 326` | 검증 사진 수 검사. 0이면 사진 수 제한을 해제하지만 분할 검사는 유지 |
| `--runs-dir ./runs_combined_v4` | 자동 실험 탐색 루트 지정. 여러 번 지정 가능 |
| `--list-models` | mAP75–95 기준으로 분석 가능한 실험 목록만 출력 |
| `--all-runs` | 동일 데이터·분할의 완료 실험을 모두 선택 |
| `--all-models` | 모델 이름별 최고 실험 하나씩 선택 |
| `--model 이름=경로` | 특정 실험을 직접 지정. 여러 번 사용 가능 |
| `--use-cached-predictions` | 저장 예측 사용. GPU 재추론 없음. 캐시 누락/해시 불일치는 중단 |
| `--device cuda:0` | 재추론할 때 사용할 장치. 기본 `auto`는 CUDA 우선 |
| `--conf 0.25` | 일반 오류 진단 신뢰도 기준. 기본 0.25 |
| `--match-iou 0.50` | 오류 진단에서 동일 객체 후보를 대응시키는 최소 IoU |
| `--iou 0.95` | 일반 오류 진단에서 위치 정답으로 인정할 IoU |
| `--pixel-tolerance 2` | 네 경계 최대 오차의 픽셀 허용 기준 |
| `--precision-top 60` | 확대 PNG 후보 최대 수. 0이면 전체 후보 |
| `--zoom 6` | 네 경계 확대 배율 (2~12) |
| `--no-oracle` | Oracle 가상 위치 교정 생략 |
| `--no-map` | COCO AP/매칭 및 Oracle 생략. 픽셀·기본 오류 분석은 수행 |
| `--skip-precision` | 픽셀 정밀 분석 생략. 기존 오류 분석만 수행 |
| `--post-nms-iou 값` | YOLO에 별도 클래스 비구분 NMS 적용. 기본은 추가 NMS OFF |
| `--use-saved-post-nms` | 실행 설정에 저장된 추가 NMS 사용 |
| `--no-post-nms` | 추가 NMS를 사용하지 않음 |
| `--refresh-report [폴더 또는 index.html]` | 기존 보고서의 모델 비교표만 갱신하고 ZIP 생성. 재분석·재추론 없음 |
| `--zip-report [폴더 또는 index.html]` | 기존 보고서와 연결 파일을 다시 ZIP으로 묶음 |
| `--self-test` | 합성 자료로 자체 테스트 |

## 10. 기존 보고서 갱신과 새 분석의 차이

- **새 분석 실행**: 새 타임스탬프 폴더를 만들고 모델 선택부터 오류 분석·픽셀 분석·Oracle·HTML·ZIP을 다시 수행한다.
- **`--refresh-report`**: 기존 `summary.json`을 이용해 HTML의 모델별 비교표만 갱신한다. 클래스별 mAP75–95 우선순위, Oracle, 픽셀 CSV를 다시 계산하지 않는다.
- **`--zip-report`**: 기존 결과를 변경하지 않고 HTML과 연결된 파일을 다시 ZIP으로 묶는다.

따라서 이전 버전에서 만든 보고서에 새 mAP75–95 기준의 클래스 우선순위와 Oracle 결과를 반영하려면 `--refresh-report`가 아니라 **새 분석을 다시 실행**해야 한다.

## 11. 권장 실행 절차

```bash
# 1) 내부 기능 검사
.venv/bin/python pill_error_analysis.py --self-test

# 2) 분석 가능한 실험과 mAP75–95 순위 확인
.venv/bin/python pill_error_analysis.py \
  --dataset-dir ./datasets_v4 --expected-val 326 \
  --runs-dir ./runs_combined_v4 --list-models

# 3) 우선 최고 실험 하나를 저장 예측으로 분석
.venv/bin/python pill_error_analysis.py \
  --dataset-dir ./datasets_v4 --expected-val 326 \
  --model baseline=runs_combined_v4/yolo26n/yolo26n_20261211T074717131451Z \
  --use-cached-predictions --out ./error_analysis_v4

# 4) 모든 호환 실험을 비교할 때 (각 실행에 유효한 캐시가 있어야 함)
.venv/bin/python pill_error_analysis.py \
  --dataset-dir ./datasets_v4 --expected-val 326 \
  --runs-dir ./runs_combined_v4 --all-runs \
  --use-cached-predictions --out ./error_analysis_v4
```

모든 실험을 한 번에 비교하기 전에 `--list-models`로 선택 대상과 제외 사유를 먼저 확인하는 것이 좋다.

