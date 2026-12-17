# pill_yolo_combined.py 사용 설명서

기준: 2026-12-14 최신 수정본(`best.pt` 선택·조기 종료·비교표 정렬 기본 기준 `mAP75–95` 적용, 동결·동결 해제·기하학적 증강 옵션·추가 진단 기본 OFF), `YOLO_TEAM_START/pill_yolo_combined.py`.

## 01. 파일의 역할과 실행 환경

YOLO 모델을 학습하고 검증한 뒤 최고 가중치, 최종 검증 예측, 학습 기록, Kaggle 제출 CSV 및 시각화 보고서를 저장한다. 이미 학습한 실험의 제출 재생성·NMS 비교·실험 집계·시각화도 가능하다.

MacBook은 SSH 작업 장치이며 실제 실행은 Ubuntu PC(RTX 3060 12GB)의 프로젝트 루트에서 한다. 명령은 기존 가상환경을 사용한다. GPU 드라이버나 CUDA 설정을 변경할 필요는 없다.

```bash
cd ~/바탕화면/codeit_project
.venv/bin/python YOLO_TEAM_START/pill_yolo_combined.py --help
```

| 데이터 버전 | 입력 경로 | 학습/검증 이미지 | 결과 상위 폴더 권장값 |
|---|---|---:|---|
| v2 | `./datasets` | 1323 / 333 | `./runs_combined` |
| v4 | `./datasets_v4` | 1312 / 326 | `./runs_combined_v4` |

v4는 팀 오류 후보 사진 18장(학습 11, 검증 7)을 제외한 독립 복사본이다. 클래스 번호표 118종은 유지한다. 실제 남아 있는 클래스 수는 검사 결과를 확인한다. 입력 폴더에는 `images/{train,val}`, `labels/{train,val}`, `data.yaml`, `class_map.json`, `dataset_split.csv`(또는 `dataset_split(1).csv`)가 필요하다. 대회 테스트 842장은 별도의 원본 `test_images`에 있다.

## 02. 가장 자주 쓰는 명령

### 데이터 검사만 실행 (학습 시작 전)

```bash
.venv/bin/python YOLO_TEAM_START/pill_yolo_combined.py --dataset-dir ./datasets --audit-only
.venv/bin/python YOLO_TEAM_START/pill_yolo_combined.py --dataset-dir ./datasets_v4 --audit-only
```

이미지와 TXT 연결, 좌표 범위, 클래스 매핑, 분할표, 그룹 교차, 완전히 동일한 파일의 분할 간 중복 등을 검사한다. 출력의 사진 수, 객체 수, 클래스 수, `split_id`, `dataset_id`를 확인한다. 이 검사는 실제 라벨 위치의 타당성까지 보장하지 않는다.

### v4 학습 (현재 권장 예시: 앞 5개 블록 고정 동결 + YOLO 기본 이미지 증강)

```bash
.venv/bin/python YOLO_TEAM_START/pill_yolo_combined.py \
  --dataset-dir ./datasets_v4 \
  --model yolo26n \
  --image-size original \
  --geometry-augment \
  --batch-size 8 \
  --epochs 100 \
  --patience 10 \
  --freeze 5 \
  --train-eval-every 0 \
  --device cuda:0 \
  --out ./runs_combined_v4
```

v2를 학습하려면 `--dataset-dir ./datasets`, `--out ./runs_combined`로 변경한다. `--model yolo26m` 등으로 모델을 교체할 수 있다. 현재 v4 비교 실험에서는 배치 8, 최대 에포크 100, 조기 종료 대기 10을 고정한다. 코드 자체의 배치·patience 기본값은 각각 2와 20이므로 위 명령처럼 반드시 명시한다. `--freeze 5`는 0~4번 블록을 학습 종료까지 동결하며, `--geometry-augment`는 원본 긴 변을 기준으로 YOLO 기본 기하 증강을 사용한다. 정사각형 학습과 동결 해제 시 GPU 메모리 사용량이 늘어날 수 있으므로 실제 배치가 8인지 확인한다.

### 기본 대조군 학습 (동결 없음, 기존 original 모드, 추가 train/val mAP 진단 생략)

```bash
.venv/bin/python YOLO_TEAM_START/pill_yolo_combined.py \
  --dataset-dir ./datasets_v4 --model yolo26n \
  --image-size original --batch-size 8 --epochs 100 \
  --patience 10 --freeze 0 --train-eval-every 0 \
  --device cuda:0 --out ./runs_combined_v4
```

`--train-eval-every 0`은 추가 공통 클래스 진단만 끈다. 최신 코드에서는 기본값이 0이므로 생략해도 된다. 매 에포크의 기존 검증, 최고 가중치 선택, 최종 팀 mAP, 시각화 보고서, 제출 CSV 생성은 유지된다. `--freeze 0`은 사용자 지정 동결 없이 학습하는 대조군이다.

## 03. 전체 학습 옵션

| 옵션 | 기본값 / 의미 |
|---|---|
| `--dataset-dir` | 학습과 `--audit-only`에 필수. v2/v4 입력 폴더 |
| `--split-csv` | 분할표 직접 지정. 두 기본 후보 내용이 다르면 직접 지정 필요 |
| `--test-dir` | 테스트 이미지 폴더 또는 대회 데이터 루트. 생략하면 프로젝트 및 KaggleHub 캐시 탐색 |
| `--model` | 기본 `yolo26m`. 아래 모델 목록 참고 |
| `--weights` | 직접 준비한 Ultralytics 객체 검출 `.pt` 경로. `--model`과 동시 사용 불가 |
| `--epochs` | 100. 최대 학습 에포크 |
| `--patience` | 코드 기본 20. 검증 성능 개선이 없을 때 조기 종료 대기 에포크 수. 현재 비교 실험은 10으로 명시 |
| `--train-eval-every` | 기본 0(추가 공통 클래스 진단 OFF). 5 등을 지정하면 활성화 |
| `--image-size`, `--size` | 1280. 양의 정수 또는 `original` |
| `--rect` | 숫자 이미지 크기에서 직사각형 입력 사용. `original`에서는 증강 옵션을 쓰지 않으면 자동 적용 |
| `--geometry-augment` | 기본 OFF. 지정하면 YOLO 기본 기하 증강 사용, `rect=False`, `multi_scale=0.0`. `--rect`와 동시 사용 불가 |
| `--freeze` | 기본 0(사용자 동결 없음). 정수 N은 앞 N개 블록, 쉼표 목록은 해당 블록 번호만 동결 |
| `--freeze-layers` | 지정한 블록 번호만 동결. 예: `--freeze-layers 0 3 5`. `--freeze`와 동시 사용 불가 |
| `--unfreeze-after` | 기본 미지정(동결 유지). N을 지정하면 처음 N에폭 동결, N+1에폭 시작에 해제 |
| `--list-layers` | 실제 모델의 최상위 블록 번호·모듈·파라미터 수 출력. 데이터셋 불필요, 학습 없음 |
| `--batch-size` | 코드 기본 2. 현재 비교 실험은 8로 명시 |
| `--workers`, `--num-workers` | 2. 데이터 로딩 작업자 수 |
| `--device` | `auto`. CUDA 우선, MPS 또는 CPU. Ubuntu RTX3060은 `cuda:0` |
| `--seed` | 42. 난수 초기값 |
| `--best-metric` | 기본 `map75_95` (`map75_95` 또는 `map50_95`). 매 에포크 `best.pt` 저장 및 조기 종료(EarlyStopping) 판정 기준 |
| `--out` | `runs_combined`. 결과 상위 경로 |
| `--post-nms-iou` | 추가 클래스 비구분 NMS 기준 (0 초과 1 이하). 새 학습 기본 OFF |
| `--no-post-nms` | 추가 NMS 명시적으로 OFF. YOLO 자체 후처리는 유지 |

현재 코드는 `optimizer="auto"`, 추론 최소 신뢰도 0.001, 최대 예측 수 100을 설정한다. 옵티마이저와 초기 학습률은 Ultralytics의 자동 선택에 맡기며, 이후 학습률은 Ultralytics의 기본 스케줄을 따른다. `config.json`의 `learning_rate: null`은 고정 초기 학습률을 지정하지 않았다는 뜻이지 학습률이 0이라는 뜻이 아니다. 실제 선택된 옵티마이저와 초기 학습률은 학습 시작 로그에서 확인하고, 에포크별 학습률은 `fit/results.csv`의 `lr/pg*` 열이 기록된 경우 확인한다. 학습률·최소 신뢰도·최대 예측 수에 별도 CLI 옵션은 없다.

지원 모델: `yolo26{n,s,m,l,x}`, `yolo11{n,s,m,l,x}`, `yolov8{n,s,m,l,x}`, `yolo12{n,s,m,l,x}`, `yolov10{n,s,m,b,l,x}`, `yolov9{t,s,m,c,e}`, `yolov5{n,s,m,l,x}u`. 중괄호 표기는 이름 목록의 축약 표현이며 실제 명령에는 `yolo26n`처럼 하나의 이름을 쓴다. 코드가 허용하는 이름이며 설치된 Ultralytics와 가중치의 실제 호환성도 필요하다.

### 최고 가중치(`best.pt`) 선택 기준 및 조기 종료 (Early Stopping)

- **`--best-metric map75_95` (기본값)**: 대회 및 팀 공식 지표에 맞춰 매 에포크 검증의 `mAP75–95`(IoU 0.75~0.95 5개 구간의 평균 AP)를 `trainer.fitness`에 반영하여 `best.pt` 저장 및 조기 종료 대기(`patience`) 여부를 판정한다. 매 에포크 검증 직후 콘솔에 `[mAP75–95 기준 best 판정]` 로그가 출력된다. 기존 Ultralytics 기본 방식(`mAP50–95`)으로 돌리려면 `--best-metric map50_95`를 명시한다.
- `--epochs 100 --patience 10`: 현재 비교 실험의 고정 설정 예시. 최대 100에포크, 선택한 검증 지표(`--best-metric`, 기본 `mAP75–95`) 기준으로 개선이 정체되면 10에포크 대기 후 종료한다.
- `--patience 20`: 코드 기본값으로 더 오래 기다린다. `--patience 0`: 조기 종료를 끈다.
- 에포크별 판정은 Ultralytics 검증 단계의 지표를 사용하며, 학습 종료 후에는 저장된 `best.pt`로 최종 팀 COCO 재채점(`score_combined`)을 수행해 `metrics.json`에 `map50`, `map50_95`, `map75_95`와 `best_metric`을 기록한다.
- 조기 종료는 학습률을 낮추는 기능이 아니다. 최고 가중치와 실제 마지막 가중치는 구분하여 저장한다.

### 원본 이미지 모드

`original`은 입력 이미지의 긴 변을 조사해 사용한다. 현재 v2/v4의 원본 사진이 가로 976, 세로 1280이면 긴 변은 1280이다. 모델의 stride에 맞는 패딩이 붙을 수 있다. 숫자 모드(예: 640)는 원본 배율 보존과 같은 의미가 아니다.

#### 원본 긴 변과 이미지 증강을 분리하는 옵션 (`--geometry-augment`)

| 입력 옵션 | 학습 배치 형태 | 이미지 증강 |
|---|---|---|
| `--image-size original` | 직사각형(`rect=True`), stride에 맞는 패딩 | 기존처럼 기하 증강 OFF, 색상 증강 유지 |
| `--image-size original --geometry-augment` | 정사각형(`rect=False`), 현재 1280×1280 목표 크기 | 설치된 Ultralytics 기본 기하 증강 사용, multi-scale OFF |
| `--image-size 1280` | 숫자 크기 기본 모드(기존 동작) | 기존 Ultralytics 설정 |
| `--image-size 1280 --rect` | 직사각형 | 기존 동작 유지. Ultralytics가 mosaic 등의 혼합 증강을 제한 |
| `--image-size 1280 --geometry-augment` | 정사각형 | 설치된 Ultralytics 기본 기하 증강 사용, multi-scale OFF |

`--geometry-augment`는 이 프로젝트에서 만든 값 없는 스위치다. 넣으면 활성화되고, 빼면 `original`에서는 기존 증강 제한이 적용된다. `--rect`와 동시에 사용할 수 없다. 원본 이미지 파일은 변경하지 않는다. 두 original 모드 모두 원본 긴 변이 동일해야 하며, 모델 stride에 맞지 않는 긴 변은 오류로 알린다.

증강 모드에서 복원하는 항목은 `scale`, `translate`, `degrees`, `shear`, `perspective`, `fliplr`, `flipud`, `mosaic`, `mixup`, `cutmix`, `copy_paste`, `close_mosaic` 중 설치된 Ultralytics 기본 설정에 존재하는 항목이다. 모든 증강을 강제로 켜는 것은 아니다. 기본값이 0인 기능은 꺼진 상태를 유지한다. 색상 증강 관련 설정은 이 옵션으로 변경하지 않는다.

| 주요 증강 옵션 | 의미 |
|---|---|
| `mosaic` | 여러 학습 사진을 합성하는 확률 |
| `scale` | 객체 확대·축소 범위 |
| `translate` | 이미지 이동 범위 |
| `fliplr`, `flipud` | 좌우·상하 반전 확률 |
| `degrees`, `shear`, `perspective` | 회전·기울임·원근 변형 |
| `mixup`, `cutmix`, `copy_paste` | 이미지·객체 혼합 증강(모델·태스크·기본값에 따라 적용 여부가 달라짐) |
| `close_mosaic` | 최대 에포크를 기준으로 마지막 일정 구간에 mosaic를 끄는 Ultralytics 설정. 조기 종료가 더 빠르면 그 구간에 도달하지 않을 수 있음 |
| `multi_scale` | 배치 입력 크기 자체를 학습 중 변경. 새 증강 옵션에서는 0.0으로 고정 |

원본 긴 변 1280을 유지하는 것과 알약 자체의 픽셀 크기를 유지하는 것은 다르다. Mosaic, 확대·축소, 이동 등으로 학습 이미지 속 알약의 위치와 크기가 달라질 수 있으며, 원본 배율이 모든 증강 이미지에서 보존된다는 뜻은 아니다. Mosaic을 사용할 수 있도록 직사각형 학습을 해제하므로, 증강 전후 비교에는 배치 형태의 변화도 포함된다.

초기 적용 설정은 학습 시작 로그와 `config.json`의 `geometry_augment`, `rect`, `training_augmentation_initial`, `train_batch_shapes_wh`에서 확인한다. 증강 모드의 `train_batch_shapes_source: "square_dataset_imgsz"`는 데이터셋의 정사각형 목표 크기를 기록한 것이며 매 배치의 실제 텐서를 측정한 값은 아니다. 초기 증강 설정은 후반 mosaic 비활성화나 각 이미지의 실제 무작위 변형을 매번 기록한 값이 아니다.

### 레이어 동결(Freezing) 및 동결 해제

동결은 사전 학습 모델의 일부 가중치를 학습 중 수정하지 않도록 고정하는 기능이다. 동결된 블록도 입력 이미지의 특징을 계산한다. 모델에서 블록을 제거하는 기능이 아니며, 동결 개수는 전체 파라미터 개수와 다르다.

#### 실제 블록 구조 확인

```bash
.venv/bin/python YOLO_TEAM_START/pill_yolo_combined.py \
  --model yolo26n --list-layers --freeze 5
```

데이터셋 없이 모델 가중치를 읽어 최상위 블록 번호(0부터 시작), Backbone/Head·Neck 영역, 모듈 이름, 입력 가중치의 파라미터 수, 요청 동결 대상을 확인한다. 가중치 파일이 없다면 모델을 불러오는 과정에서 다운로드가 필요할 수 있다. 모델마다 블록 구조가 다르므로 다른 YOLO 모델에 동일한 번호의 의미를 그대로 적용하지 않는다. 클래스 수에 맞춰 실제 학습 모델이 구성되면 파라미터 수가 달라질 수 있다.

#### 동결 옵션 사용법

| 옵션 | 동작 |
|---|---|
| `--freeze 0` | 사용자 동결 없음(기본값). 프레임워크 자체 고정 파라미터는 유지 |
| `--freeze 3` | 0~2번 블록 고정 동결 |
| `--freeze 5` | 0~4번 블록 고정 동결 |
| `--freeze 10` | 0~9번 블록 고정 동결 |
| `--freeze 11` | 0~10번 블록 고정 동결 |
| `--freeze 0,3,5` | 0, 3, 5번 블록만 고정 동결 |
| `--freeze-layers 5` | 5번 블록 하나만 동결 |
| `--freeze-layers 0 3 5` | 0, 3, 5번 블록만 동결 |
| `--freeze 5 --unfreeze-after 5` | 0~4번을 1~5에폭 동결하고 6에폭 시작에 해제 |
| `--freeze 11 --unfreeze-after 5` | 0~10번을 1~5에폭 동결하고 6에폭 시작에 해제 |

`--freeze 5`는 5번 블록 하나가 아니라 앞쪽 5개 블록을 뜻한다. 번호를 직접 지정하려면 쉼표 목록 또는 `--freeze-layers`를 사용한다. `--freeze`와 `--freeze-layers`는 동시에 지정할 수 없다. 실제 모델의 범위를 벗어난 블록 번호, 음수, 중복 번호, 가중치가 없는 블록만 선택하거나 모든 가중치 블록을 동결하는 설정은 허용하지 않는다.

`--unfreeze-after`는 동결 설정과 함께 사용하며 1 이상, `--epochs` 미만이어야 한다. 해제 시 기존 옵티마이저(optimizer), 학습률 스케줄러(scheduler), 조기 종료, 에포크 번호, 최고 가중치 선택 방식은 유지한다. 사용자 동결만 해제하고 프레임워크 자체 고정 대상은 유지한다. 자동 해제는 단일 장치의 비컴파일 학습을 지원하며, 동결 파라미터가 옵티마이저에서 제외되는 Ultralytics 버전에서는 안전하지 않은 해제를 막기 위해 오류로 종료한다. 해제 전에 조기 종료하면 실제 해제 기록이 없을 수 있다.

#### 동결 후 해제 실험 명령

```bash
.venv/bin/python YOLO_TEAM_START/pill_yolo_combined.py \
  --dataset-dir ./datasets_v4 \
  --model yolo26n \
  --image-size original \
  --geometry-augment \
  --batch-size 8 \
  --epochs 100 \
  --patience 10 \
  --freeze 5 \
  --unfreeze-after 5 \
  --train-eval-every 0 \
  --device cuda:0 \
  --out ./runs_combined_v4
```

백본 전체 동결 후 해제를 시험하려면 실제 YOLO26n의 `--list-layers`에서 백본이 0~10번인지 확인한 뒤 위 명령의 `--freeze 5`만 `--freeze 11`로 변경한다. 고정 동결을 시험하려면 `--unfreeze-after 5`를 제거한다. 동결과 증강의 효과를 비교할 때는 같은 데이터셋·분할, 초기 가중치, 배치 8, 최대 에포크 100, patience 10, seed, 학습률 정책을 사용한다.

| 비교 실험 | 증강 옵션 | 동결 옵션 |
|---|---|---|
| 기존 전체 학습 대조군 | 생략 | `--freeze 0` |
| 기존 고정 동결 대조군 | 생략 | `--freeze 5` |
| 증강 + 고정 동결(현재 권장) | `--geometry-augment` | `--freeze 5` |
| 증강 + 전체 학습 | `--geometry-augment` | `--freeze 0` |
| 증강 + 동결 후 해제 | `--geometry-augment` | `--freeze 5 --unfreeze-after 5` |

모든 행은 `--image-size original`을 공통으로 사용한다. 결과 비교에서는 실제 학습 배치가 같은지 확인한다. 증강 활성화 시 입력 배치 형태도 달라지므로 순수한 증강 효과만 분리한 실험이라고 해석하지 않는다. 동결이나 증강의 성능 향상 여부는 실험 결과로 판단한다.

## 04. 추가 NMS 및 제출 CSV

NMS(Non-Maximum Suppression)는 예측 상자끼리 IoU를 계산하여 신뢰도가 높은 상자를 남기는 후처리다. 추가 NMS는 클래스가 달라도 기준 이상 겹치면 제거한다. 실제 GT를 사용하지 않으므로 정확한 예측을 제거할 수도 있다.

| 상황 | 적용 정책 |
|---|---|
| 새 학습에서 생략 | 추가 NMS OFF |
| 기존 실행에 `post_nms_iou` 저장 | 저장값 사용 |
| 구버전 실행에 설정 없음 | OFF |
| `--no-post-nms` 명시 | OFF |
| `--post-nms-iou 0.95` 명시 | 0.95 사용 |

### 학습 없이 제출 파일 재생성

실제 실행 폴더를 먼저 확인한다. 아래 예시에서 `RUN`의 값을 해당 경로로 교체한다. v2 모델도 같은 방식이다.

```bash
ls -d runs_combined_v4/yolo26n/*/
RUN='runs_combined_v4/yolo26n/실제_실행폴더명'
.venv/bin/python YOLO_TEAM_START/pill_yolo_combined.py \
  --make-submission "$RUN" --no-post-nms --device cuda:0
```

저장 NMS 설정을 따르려면 `--no-post-nms`를 빼면 된다. 기존 `submission.csv` 또는 제출 메타데이터가 있으면 새 파일은 `submission_regenerated/<UTC시각>/submission.csv`와 `submission_info.json`으로 저장된다. 기존 제출 결과를 보호한다. 출력된 경로를 Kaggle에 직접 업로드한다. YOLO 코드에는 자동 업로드 옵션이 없다.

테스트 폴더를 자동 탐색하지 못하면 `--test-dir "$HOME/.cache/kagglehub/competitions/ai-16-object-detection/sprint_ai_project1_data/test_images"`를 추가한다. 테스트 842장의 정답은 비공개이며 CSV 생성은 평가 점수 확인이 아니다.

### 검증 데이터로 추가 NMS 효과만 비교 (재학습 없음)

```bash
.venv/bin/python YOLO_TEAM_START/pill_yolo_combined.py \
  --validate-post-nms --dataset-dir ./datasets_v4 \
  --out ./runs_combined_v4 --post-nms-iou 0.95 --device cuda:0
```

현재 데이터/분할과 일치하는 완료 YOLO 중 저장된 팀 `mAP75–95`(기록이 없는 구버전은 `mAP50–95`) 최고 실행을 자동 선택한다. 실행을 직접 선택하려면 `--validate-post-nms "$RUN"`으로 바꾼다. 같은 원본 예측에 추가 NMS 전후를 적용해 세 mAP와 예측 수를 비교한다. 결과는 선택된 실행의 `post_nms_validation/<시각>/comparison.json`에 저장되며 기존 학습 지표를 바꾸지 않는다.

## 05. 평가 지표 및 과적합 진단

- 에포크별 `fit/results.csv`: Ultralytics의 검증 mAP, Precision, Recall, 손실. `best.pt`는 `--best-metric`(기본 `map75_95`, IoU 0.75~0.95 평균 AP) 기준으로 선택한다.
- 최종 `metrics.json`: `best.pt`로 검증을 다시 추론하여 팀 COCO mAP50, mAP50–95, mAP75–95 및 `best_metric`, `ultralytics_best_val_map75_95`를 저장한다. P/R은 최고 가중치 에포크의 기존 Ultralytics 값이다. 최종 추가 NMS 설정과 에포크 검증의 후처리는 다를 수 있다.
- mAP50–95는 IoU 0.50~0.95(0.05 간격)에서의 평균 AP, mAP75–95는 0.75~0.95의 평균 AP다. P/R은 분류 정확도와 같은 지표가 아니며, Faster R-CNN의 P/R 기준 선택 방식과 다르다.
- 추가 공통 클래스 진단(기본 OFF, 필요할 때만 활성화): 동일한 에포크의 가중치로 train/val 전체 사진을 각각 추론하고 양쪽에 정답이 있는 클래스만 같은 COCO 평가 방식으로 비교한다. 학습 데이터 평가 점수가 지속 상승하면서 검증 점수가 하락하는지 확인한다.

`--train-eval-every 5`는 첫 에포크, 5의 배수, 실제 마지막 에포크의 체크포인트를 임시 저장한다. 추가 추론·채점은 학습 종료 후 수행한다. 50에포크 완료 시 11회, v4에서는 최대 18,018장(1,638×11)의 추가 추론이 발생한다. `--train-eval-every 0`이 최신 기본값이며, 생략해도 추가 진단을 하지 않는다. 활성화하려면 `--train-eval-every 5`처럼 양의 정수를 지정한다. 추가 진단을 끄더라도 매 에포크 검증, 조기 종료, 최종 best.pt 평가, 기존 loss/mAP 그래프와 동결 기록은 유지된다. 성공한 임시 체크포인트만 삭제되며 실패한 진단은 별도 기록한다. 예전 실험에 중간 체크포인트가 없다면 과거 곡선은 소급 생성할 수 없다.

YOLO의 공통 mAP 진단은 추가 고정 가중치 loss를 계산하지 않는다. 기존 train/val loss 그래프는 기존 Ultralytics 기록을 표시한다. 학습 중 증강 및 가중치 갱신 조건 차이가 있으므로 손실 절대값의 단순 비교에 주의한다.

## 06. 저장 결과 및 시각화 (별도 plot_overfitting.py 불필요)

```text
runs_combined_v4/<모델>/<실행>/
├── config.json, metrics.json
├── dataset_audit.json, dataset_split.csv, class_map.json, data.source.yaml
├── fit/results.csv, fit/args.yaml                  # Ultralytics 학습 기록·초기 설정
├── fit/weights/best.pt, last.pt
├── epoch_times.csv, timing.json
├── freeze_summary.json, freeze_epochs.csv          # 동결 실험 기록(사용자 동결 없음 포함)
├── diagnostic_metrics.csv, diagnostic_summary.json  # 추가 진단 사용 시
├── diagnostic_checkpoints/                         # 임시 또는 실패 보존 파일
├── validation_predictions.json                      # 최종 검증 예측 공통 형식
├── submission.csv, submission_info.json
├── submission_regenerated/                         # 재생성 시
└── post_nms_validation/                            # NMS 실험 시
```

`validation_predictions.json`은 원본 약 ID, 신뢰도, 원본 픽셀 XYXY, 데이터/분할 ID, 추론 조건과 가중치 식별값을 보존한다. 저장에 실패하면 로그와 `metrics.json`을 확인한다. 오류 분석기의 `--predictions`로 재추론 없이 사용할 수 있다.

`timing.json`의 공통 학습 총시간에는 에포크별 학습·검증·저장·임시 체크포인트 복사가 포함된다. 학습 종료 후 추가 진단 시간은 별도 파일/필드에 기록한다. Faster R-CNN은 추가 진단이 학습 도중 포함되므로 시간 비교 시 범위를 맞춰 해석한다.

### 추가된 동결·증강 실험 기록

| 파일/항목 | 내용 |
|---|---|
| `config.json` | `freeze`, `freeze_mode`, `freeze_requested`, `freeze_requested_blocks`, `freeze_unfreeze_after` 등 요청 설정 및 최종 동결 요약. `geometry_augment`, `rect`, `image_size`, `train_batch_shapes_wh`로 입력 정책 확인 |
| `config.json`의 `training_augmentation_initial` | `--geometry-augment` 사용 시 학습 시작에 기록한 기하 증강 값, `multi_scale`, `rect` |
| `fit/args.yaml` | Ultralytics 자체의 저장된 학습 인자. 실제 적용 설정과 로그를 함께 확인 |
| `freeze_summary.json` | 동결 요청 및 실제 상태 요약, 초기·최종 블록별 파라미터 수, 보호 대상 패턴, 실제 해제 에포크, 검증 기록 상태 |
| `freeze_epochs.csv` | 완료 에포크별 동결 상태(`stage`), 동결 블록 번호, 전체·학습 가능·동결 파라미터 수와 비율, 선택된 BatchNorm 상태, CUDA 학습 peak 메모리 |
| `metrics.json` | 기존 최종 팀 평가값과 초기·최종·best 에포크 동결 요약 및 CUDA 학습 peak 메모리 |
| `comparison.csv` | 기존 점수·학습시간과 동결 관련 요약 열. `input_mode`가 `original+augment`이면 원본 긴 변 기반 증강 실험 |
| 보고서 `summary.csv`, `index.html` | 동결 관련 요약, 실제 해제 에포크, 학습 가능/동결 비율 및 CUDA peak 그래프. 증강 실험의 초기 설정은 HTML 실행별 참고 기록에 표시 |

동결 요약의 주요 필드는 `freeze_initial_trainable_pct`(초기 학습 가능 비율), `freeze_final_trainable_pct`(마지막 완료 에포크의 학습 가능 비율), `freeze_best_trainable_pct`(best.pt 선택 에포크의 학습 가능 비율), `freeze_unfreeze_epoch`(실제 완료된 해제 에포크), `freeze_status`(기록 상태)다. 초기 사용자 동결 파라미터와 프레임워크 자체 동결 파라미터는 별도로 집계한다. 동결 검증은 실제 학습 모델의 `requires_grad`(가중치 기울기 계산 여부), 옵티마이저 등록 및 첫 배치의 BatchNorm 모드를 확인하는 것이며 모든 가중치 값을 전후 비교하는 검사는 아니다.

`cuda_train_peak_allocated_mib`, `cuda_train_peak_reserved_mib`는 학습 단계의 PyTorch CUDA 최대 할당·예약 메모리(MiB)다. 학습 준비, 검증, 추론과 다른 프로세스의 메모리는 포함하지 않는다. CPU/MPS 또는 구버전의 미기록 값은 0으로 해석하지 않는다. 실제 해제 전 조기 종료하거나 기록이 불완전한 경우 `freeze_status`, `freeze_unfreeze_epoch`, `freeze_epochs.csv`를 함께 확인한다.

### 기존 실험 비교표 / HTML 재생성

```bash
.venv/bin/python YOLO_TEAM_START/pill_yolo_combined.py --compare runs_combined_v4
.venv/bin/python YOLO_TEAM_START/pill_yolo_combined.py --report runs_combined_v4
```

- `--compare`: YOLO 실험만 팀 `mAP75–95` 내림차순으로 출력하고 `runs_combined_v4/comparison.csv`를 갱신한다. 기존 점수·시간과 함께 동결 요청/실제 해제 시점, 초기→최종 학습 가능 비율, CUDA peak 메모리를 확인한다. `original+augment`는 `original`과 구분한다. 숫자 크기의 증강 실험은 `input_mode`가 `square`일 수 있으므로 `config.json`을 함께 확인한다.
- `--report`: 해당 결과 폴더의 YOLO 및 Faster R-CNN 기록을 읽어 프로젝트 루트 `overfit_report/<대상명>__<UTC시각>/index.html`, `summary.csv`, `charts/`를 생성한다. 단일 실행은 `--report "$RUN"`으로 지정한다. 재학습/추론은 없다.
- 보고서는 그래프를 HTML에 내장하므로 Mac에서 HTML을 열 수 있다. CSV까지 보관하려면 보고서 폴더 전체를 다운로드한다. 이 기능은 자동 ZIP을 만들지 않는다.
- YOLO와 Faster R-CNN의 통합 비교 CSV는 Faster R-CNN의 `--compare runs_combined_v4`를 사용한다.

## 07. 실험 결과 확인 및 주의 사항

1. `--audit-only`에서 v4 1312/326장인지 확인한다. 클래스 수와 ID는 실제 결과를 따른다.
2. 학습 로그에서 GPU 장치, 입력 크기, 실제 배치, 완료 에포크 수를 확인한다.
3. `metrics.json`의 팀 mAP, `best_epoch`, `dataset_id`, `split_id`, `post_nms_iou`를 확인한다.
4. 추가 진단은 기본 OFF다. 진단 실패/생략을 0점으로 해석하지 않는다. 활성화한 실험에서는 `diagnostic_summary.json`을 확인한다.
5. v2와 v4의 검증 사진이 다르므로 각각의 mAP 차이만으로 데이터 정제 효과를 확정할 수 없다. 같은 검증 자료로 재평가해야 한다.
6. CUDA OOM이면 먼저 배치를 줄인다. 이미지 해상도 변경은 새로운 실험 조건이므로 기록한다. 기존 GPU/CUDA를 재설치하지 않는다.

7. 동결 실험은 `freeze_summary.json`, `freeze_epochs.csv`에서 요청과 실제 동결 상태, 실제 해제 에포크를 확인한다. `--freeze 0`도 프레임워크 자체 고정 파라미터가 있을 수 있다.
8. 증강 실험은 `config.json`의 `geometry_augment`, `rect`, `training_augmentation_initial`과 `fit/args.yaml`을 확인한다. 같은 original이라도 증강 여부에 따라 입력 배치 형태가 달라진다. 비교할 때 초기 설정, 실제 배치, 학습률 로그, 데이터/분할 ID가 동일하거나 어떤 항목이 다른지 구분한다.

검증 범위: 2026-12-14 최신 `mAP75–95` 최고 가중치 선택(`--best-metric`)·동결·증강 수정 소스 및 실제 `--help` 출력 기준 설명서다.
