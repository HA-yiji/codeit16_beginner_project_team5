# pill_faster_rcnn_team.py 사용 설명서

기준: 프로젝트 수정본 V2 (2026-12-10), `faster-r-cnn/pill_faster_rcnn_team.py`.

## 01. 역할과 실행 환경

Faster R-CNN(MobileNetV3-Large FPN)을 학습하고 팀 COCO 검증 점수로 최고 가중치를 선택한다. 에포크별 학습 손실, 검증 점수, 동적 학습률, 공통 클래스 mAP/고정 가중치 손실, 시간, 제출 CSV를 기록한다. YOLO와 Faster R-CNN의 실험을 통합 집계하고 HTML 보고서를 생성할 수 있다.

Ubuntu 프로젝트 루트에서 기존 `.venv`를 사용한다. MacBook에서 SSH로 접속해도 실제 실행은 RTX 3060 12GB가 있는 Ubuntu에서 한다.

```bash
cd ~/바탕화면/codeit_project
.venv/bin/python faster-r-cnn/pill_faster_rcnn_team.py --help
```

| 버전 | 입력 경로 | 학습 / 검증 사진 | 권장 결과 경로 (`--out`) |
|---|---|---:|---|
| v2 | `./datasets` | 1323 / 333 | `./runs_combined/faster_rcnn` |
| v4 | `./datasets_v4` | 1312 / 326 | `./runs_combined_v4/faster_rcnn` |

v4는 v2의 오류 후보 18장을 제외한 독립 복사본으로 클래스 매핑 118종 및 남은 데이터의 분할을 유지한다. `--dataset-dir`에는 `images/{train,val}`, `labels/{train,val}`, `data.yaml`, `class_map.json`, 분할 CSV가 있어야 한다. 생략 시 확장 데이터가 아니라 예전 대회 원본(56종) 학습 모드로 진입하므로 현재 프로젝트에서는 명시한다.

## 02. 자주 쓰는 명령

### 데이터 검사

```bash
.venv/bin/python faster-r-cnn/pill_faster_rcnn_team.py --dataset-dir ./datasets_v4 --audit-only
```

학습하지 않고 분할, 사진/라벨 대응, 클래스 번호 및 좌표 등을 검사한다. 분할표의 사진 수만 확인할 때는 `--audit-only` 대신 `--check-split`을 사용한다. 두 옵션은 함께 쓰지 않는다. v2는 `./datasets`로 변경한다.

### v4 학습

```bash
.venv/bin/python faster-r-cnn/pill_faster_rcnn_team.py \
  --dataset-dir ./datasets_v4 \
  --image-size original \
  --batch-size 8 \
  --epochs 50 \
  --learning-rate 0.0003 \
  --lr-scheduler plateau \
  --train-eval-every 5 \
  --device cuda:0 \
  --out ./runs_combined_v4/faster_rcnn
```

배치 8은 기존 사용 사례를 반영한 예시이며 메모리 부족 시 4 또는 2로 줄인다. v2를 학습할 때는 `--dataset-dir ./datasets --out ./runs_combined/faster_rcnn`을 사용한다. Faster R-CNN의 `--out`은 모델별 폴더를 포함해야 YOLO와 공통 결과 구조가 유지된다.

학습 전 테스트 이미지 842장을 확인하며, 없으면 학습을 시작하지 못할 수 있다. `--test-dir "$HOME/.cache/kagglehub/competitions/ai-16-object-detection/sprint_ai_project1_data/test_images"`를 추가할 수 있다.

### 추가 진단의 시간 줄이기

```bash
.venv/bin/python faster-r-cnn/pill_faster_rcnn_team.py \
  --dataset-dir ./datasets_v4 --image-size original \
  --batch-size 2 --epochs 50 --train-eval-every 10 --no-eval-loss \
  --device cuda:0 --out ./runs_combined_v4/faster_rcnn
```

`--no-eval-loss`는 추가 고정 가중치 손실 검사만 끈다. `--train-eval-every 0`은 train/val 공통 클래스 mAP와 추가 손실 진단 모두 생략한다. 매 에포크 학습 손실 및 검증 점수는 유지된다.

## 03. 학습 및 입력 옵션

| 옵션 | 기본값 / 의미 |
|---|---|
| `--dataset-dir` | 확장 데이터 입력 폴더. v2/v4에서 반드시 지정 |
| `--data-dir` | 원본 대회 모드에서만 원본 데이터 폴더 지정 |
| `--test-dir` | 테스트 PNG 폴더 또는 대회 루트. 생략 시 자동 탐색 |
| `--split-csv`, `--split-csv-path` | 분할표 직접 지정 |
| `--data-yaml`, `--data-yaml-path` | 원본 모드의 YAML 지정. 확장 모드는 입력 묶음의 data.yaml만 사용 |
| `--class-map`, `--class-mapping-path` | 원본 모드 클래스 매핑 지정. 확장 모드는 묶음의 class_map.json만 사용 |
| `--member-name` | 팀원 이름 기록(선택) |
| `--device` | auto, CUDA 가능 시 `cuda:0`, 아니면 CPU. `mps`도 직접 선택 가능 |
| `--epochs` | 15 |
| `--batch-size`, `--batch` | 2 |
| `--image-size`, `--size` | 640 또는 양의 정수, `original` |
| `--learning-rate`, `--lr` | 초기 0.0003 |
| `--lr-scheduler` | `plateau` (동적 조절), `none` (고정) |
| `--num-workers`, `--workers` | 2 |
| `--train-eval-every` | 5. 첫/마지막 및 N의 배수; 0은 추가 진단 생략 |
| `--eval-loss`, `--no-eval-loss` | 추가 고정 가중치 손실 측정 기본 ON. OFF는 `--no-eval-loss` |
| `--seed` | 42 |
| `--conf-threshold` | 0.001. 모델 반환 최소 신뢰도 |
| `--max-detections` | 100. 모델의 사진당 최대 탐지 수 |
| `--out` | 확장 모드 `runs_combined/faster_rcnn`, 원본 모드 `runs/faster_rcnn` |

모델은 `fasterrcnn_mobilenet_v3_large_fpn`으로 고정되어 있고 AdamW를 사용한다. YOLO의 `--model`, `--patience`, 추가 NMS 옵션은 이 코드에 없다. `original`은 원본 크기를 유지하며 배치 패딩을 사용한다. 숫자 해상도는 비율을 유지해 긴 변을 해당 값으로 조정한다.

## 04. 동적 학습률과 조기 종료의 차이

이 코드에는 별도의 Early Stopping(조기 종료) 기능이 없다. 요청한 에포크를 계속 학습하면서 검증 mAP50–95 정체 시 `ReduceLROnPlateau`로 다음 에포크의 학습률을 낮춘다.

| 스케줄러 설정 | 현재 값 | 의미 |
|---|---|---|
| `mode` | max | 높은 검증 점수 선호 |
| `patience` | 2 | 충분한 개선 없는 에포크를 기다림. PyTorch는 허용 횟수를 초과하면 감소 |
| `factor` | 0.5 | 현재 학습률을 절반으로 감소 |
| `cooldown` | 3 | 감소 뒤 다시 감소하기 전 대기 구간 |
| `threshold` | 0.001 | 유의미한 개선으로 인정하는 차이 |
| `threshold_mode` | abs | 절대 차이 기준 |
| `min_lr` | 0.00001 | 최소 학습률 |
| `eps` | 1e-8 | 너무 작은 갱신 무시 |

스케줄러의 세부 값은 현재 코드에 고정되어 있다. `--lr-scheduler none`을 지정하면 학습률을 일정하게 유지한다. `lr_used`는 해당 에포크에 사용된 값, `next_lr`는 검증 뒤 다음 에포크에 적용하도록 결정한 값이다. 마지막 에포크 뒤의 `next_lr`는 실제 사용되지 않을 수 있다.

최고 가중치 저장 기준은 스케줄러의 `threshold`와 별개다. 실제 검증 mAP50–95가 기존 최고보다 높으면 저장한다.

## 05. 평가 및 과적합 검사

매 에포크 학습 후 같은 검증 자료에서 팀 COCO mAP50/mAP50–95/mAP75–95, Precision, Recall, F1을 계산한다. P/R/F1은 IoU 0.50의 COCO 대응 결과를 이용하고, 실제 관측 신뢰도 기준 중 클래스별 평균 F1이 가장 높은 기준을 선택한다. YOLO의 Ultralytics 평활화 F1 기반 P/R과 세부 구현이 다르다.

`--train-eval-every 5`는 첫/마지막/5배수 에포크에서 다음을 추가 측정한다.

- `train_common_map50_95`, `val_common_map50_95`: 같은 가중치에서 두 분할에 공통으로 존재하는 클래스만 같은 팀 평가 방식으로 비교한다.
- `train_eval_loss`, `val_eval_loss`: 가중치와 정규화 통계를 고정한 상태의 별도 손실 측정이다. `--no-eval-loss`이면 생략한다.
- `train_loss`: 실제 학습 중 배치마다 측정한 평균 손실이다. 진단 손실과 측정 시점이 다르다.

추가 진단은 학습 중 수행되므로 전체 학습 시간이 늘어난다. YOLO V2는 공통 mAP를 학습 종료 후 따로 측정하며 동일 고정 가중치 loss 진단은 제공하지 않는다. 학습 시간을 비교할 때는 각 모델의 추가 진단 포함 범위를 확인한다.

## 06. 기존 가중치로 제출 재생성

```bash
ls -d runs_combined_v4/faster_rcnn/*/
RUN='runs_combined_v4/faster_rcnn/실제_실행폴더명'
.venv/bin/python faster-r-cnn/pill_faster_rcnn_team.py \
  --make-submission "$RUN" --device cuda:0
```

`RUN`은 실제 경로로 바꾼다. `best_faster_rcnn.pt`, `classes.json`, `config.json`이 있어야 한다. 학습 당시 클래스 번호, 모델 구조, 원본 모드, 추론 설정을 복원한다. `--make-submission`은 CSV만 생성하고 Kaggle에 업로드하지 않는다.

기존 `submission.csv`, `submission_info.json` 또는 제출 로그가 있으면 새 결과를 `submission_regenerated/<UTC시각>/`에 저장한다. 기존 제출 결과와 가중치는 보존한다. 자동 업로드를 원하면 **학습 실행에만** `--submit`을 명시할 수 있지만, 기존 Kaggle CLI 인증·설치가 필요하고 실제 제출이 발생한다. 일반적으로 CSV를 직접 검토하고 업로드하는 것이 안전하다.

## 07. 저장 결과

```text
runs_combined_v4/faster_rcnn/<실행>/
├── best_faster_rcnn.pt          # 최고 state_dict (별도 last.pt 없음)
├── config.json, metrics.json
├── classes.json, dataset_audit.json
├── epoch_metrics.csv, epoch_times.csv, timing.json
├── predictions.json, val_image_ids.json  # 기존 팀 형식
├── validation_predictions.json          # 공통 오류 분석 형식
├── submission.csv, submission_info.json
└── submission_regenerated/              # 재생성 시
```

`classes.json`은 내부 0-based 번호와 원래 약 번호를 연결한다. Faster R-CNN 모델 내부에서는 배경을 위해 1을 더하고 모델 출력에서는 다시 1을 뺀다. 기존 `predictions.json`은 팀 내부 class_id와 XYWH를 사용한다. 새 `validation_predictions.json`은 원본 category_id, 원본 XYXY, 신뢰도 및 출처 정보를 저장한다. 두 파일은 포맷이 다르다. 오류 분석기에는 공통 형식의 파일을 넘긴다.

## 08. 통합 비교 및 시각화

### 두 모델 통합 비교 CSV

```bash
.venv/bin/python faster-r-cnn/pill_faster_rcnn_team.py --compare runs_combined_v4
```

`runs_combined_v4/team_comparison/comparison.csv`가 생성·갱신된다. v2만 비교하려면 `--compare runs_combined`, v2와 v4를 한 표에 모으려면 `--compare runs_combined runs_combined_v4`를 사용한다(저장 위치는 첫 번째 폴더). 데이터 및 분할 ID가 다른 실험을 그대로 공정한 성능 순위라고 해석하지 않는다.

### HTML 시각화

```bash
.venv/bin/python faster-r-cnn/pill_faster_rcnn_team.py --report runs_combined_v4
```

두 모델을 함께 표시하는 보고서가 `overfit_report/<대상명>__<UTC시각>/index.html`에 생성된다. 단일 실행은 `--report "$RUN"`으로 선택한다. `--report`에 경로를 생략하면 `--out` 또는 `runs_combined/faster_rcnn`을 읽으므로 통합 보고서에는 명시적 경로를 권장한다. `--report`는 학습·GPU 추론 없이 저장된 기록을 읽는다. HTML에 그래프를 내장하며 `summary.csv`와 `charts/`도 저장한다. 별도의 plot_overfitting.py는 필요 없다.

그래프 해석: 같은 가중치에서 train mAP는 상승하지만 val mAP가 지속 하락하는지, 진단 train loss는 줄고 val loss가 늘어나는지 확인한다. 단일 점수만으로 과적합을 확정하지 않는다. 최고점 에포크와 마지막 에포크를 구분한다.

## 09. 실험 검증 체크

`--audit-only`에서 데이터 수와 ID 확인 → 학습 로그의 크기/장치/배치 확인 → `epoch_metrics.csv`의 LR 변화 및 진단 기록 확인 → `metrics.json`에서 최고 에포크와 팀 mAP 확인 → 제출 경로 확인 → 통합 보고서 확인.

v2와 v4는 검증 사진이 333장/326장으로 다르다. 데이터 정제 효과는 공통 검증 자료에서 별도로 비교해야 한다. 학습 코드의 기본 검사는 라벨 자체의 정확성을 보증하지 않는다.

검증 범위: 최신 V2 소스 및 `--help`를 확인한 설명서이며, 실제 Ubuntu GPU 학습은 이 문서 작성 과정에서 실행하지 않았다.
