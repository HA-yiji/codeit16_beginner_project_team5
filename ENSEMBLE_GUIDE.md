# 앙상블 모델 사용 안내

YOLO26m 두 모델, YOLO12m, Cascade R-CNN의 예측을 Weighted Boxes Fusion(WBF)으로 결합합니다.

## 파일 구성

```text
├── main.py                 # 앙상블 실행
└── models/
    ├── yolo.py             # YOLO 추론
    ├── train.py            # 네 모델 학습 및 가중치 전달
    ├── rcnn.py             # Cascade 추론
    ├── cascade_rcnn.py     # Cascade 모델 구조와 학습 코드
    ├── wbf.py              # 예측 박스 결합
    ├── class_map.json      # 학습용 클래스와 원본 약 번호 연결
    ├── __init__.py         # 이 폴더를 파이썬 패키지로 사용한다는 표시
    ├── requirments.txt     # 필수 패키지 모음
    └── cascade_config.json # Cascade 모델 설정
    
```

## 준비

**프로그램과 패키지**

- Python
- PyTorch, Torchvision
- Ultralytics
- Pillow, PyYAML, NumPy, pycocotools

**필수 패키지 설치**

```bash
pip install -r requirements.txt
```

**데이터와 가중치**

- [v4 데이터셋](https://drive.google.com/file/d/1i_1_IFbD59tzGNo-q7fspg8eguqg_SvI/view?usp=sharing)과 v4 분할표
- YOLO26m·YOLO12m 사전학습 가중치
- 추론할 이미지 폴더

Cascade 사전학습 가중치는 학습 코드에서 불러옵니다.

## 실행

### 1. 학습 후 추론

`main.py` 상단에서 `TRAIN_FIRST = True`로 설정하고 경로를 입력합니다.

| 설정 | 내용 |
| --- | --- |
| `DATASET_DIR` | 압축을 푼 v4 데이터셋 폴더 |
| `SPLIT_CSV` | v4 학습·검증 분할표 |
| `PRETRAINED_YOLO26M` | YOLO26m 사전학습 가중치 |
| `PRETRAINED_YOLO12M` | YOLO12m 사전학습 가중치 |
| `IMAGE_DIR` | 학습 후 추론할 이미지 폴더 |

`EPOCHS = 1`은 학습부터 추론까지 연결을 확인하기 위한 설정입니다. 생성된 가중치는 `runs_pipeline/`에 저장됩니다.

### 2. 기존 가중치로 추론

이미 학습한 가중치를 사용하려면 `TRAIN_FIRST = False`로 변경하고, `IMAGE_DIR`과 네 가중치의 경로를 입력합니다.

가중치의 클래스 순서는 `models/class_map.json`과 일치해야 합니다. Cascade 가중치는 `models/cascade_config.json`의 모델 구조와 일치해야 합니다.

### 3. 실행 및 결과 확인

프로젝트 폴더에서 `python main.py`를 실행하면, 실행한 위치에 `ensemble_predictions.csv`가 생성됩니다.

결과에는 이미지 파일명, 약 번호, 박스 좌표와 신뢰도가 저장됩니다. 박스 좌표는 원본 이미지의 픽셀 기준입니다. 별도 제출 형식이 필요하다면 CSV를 변환해야 합니다.

## 최종 실험 설정

| 모델 | 입력 크기 | WBF 비중 |
| --- | --- | ---: |
| YOLO26m A | 1280 | 1 |
| YOLO26m B | 1280 | 1 |
| YOLO12m | 640 | 1 |
| Cascade R-CNN | 원본 크기 | 1 |

WBF의 박스 결합 IoU 기준은 0.55입니다. Cascade 예측은 신뢰도 0.05 이상을 사용합니다.

