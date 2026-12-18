# 💊 알약 데이터셋

알약의 위치와 종류를 학습하기 위해 기본 제공 데이터와 AI Hub 조합 이미지를 선별하고 정제했습니다.

이 브랜치에서는 최종 데이터셋인 **v4**와 데이터 구성 과정을 안내합니다.

## 데이터 다운로드

- [v4 데이터셋 다운로드](https://drive.google.com/file/d/1i_1_IFbD59tzGNo-q7fspg8eguqg_SvI/view?usp=sharing)

다운로드한 파일에는 학습·검증 이미지와 YOLO 형식 라벨, 클래스 연결표가 포함되어 있습니다.

## v4 데이터셋

v4는 v2 데이터에서 모델 예측과 정답을 비교해 확인한 오류 후보 이미지 18장을 제외한 데이터셋입니다.

| 구분 | 이미지 수 |
| --- | ---: |
| 학습 | 1,312장 |
| 검증 | 326장 |
| 합계 | 1,638장 |

- 알약 종류: 118종
- 같은 알약 조합이 학습과 검증 양쪽에 들어가지 않도록 분할

## 데이터 구조

```text
combined_yolo_data_v4/
├── images/
│   ├── train/
│   └── val/
├── labels/
│   ├── train/
│   └── val/
├── class_map.json
└── data.yaml
```

- `images/`: 학습 및 검증 이미지
- `labels/`: 이미지에 대응하는 YOLO 형식 라벨
- `class_map.json`: 학습용 클래스 번호와 원본 약 번호 연결표
- `data.yaml`: 데이터 경로와 클래스 정보

## 사용 방법

1. 위 링크에서 데이터셋을 다운로드하고 압축을 풉니다.
2. `data.yaml`의 경로 설정을 확인합니다.
3. 학습 코드에서 `data.yaml`의 경로를 지정합니다.

> 사용하는 코드나 Ultralytics 버전에 따라 `data.yaml`의 `path`에 데이터 폴더 경로를 직접 입력해야 할 수 있습니다.

## 최종 데이터 구성 과정

- [데이터 선별 및 구성 노트북](data_preparation.ipynb)
- [v4 학습·검증 분할표](dataset_split_v4.csv)

노트북은 데이터 구성 과정을 이해하기 위한 참고 자료입니다. 동일한 v4 데이터셋을 사용하려면 위에서 제공하는 데이터셋을 내려받아 주세요.

## 데이터 version 구성과정

- [v2 데이터 선별 및 출처](https://github.com/wjdalsdb456/codeit16_beginner_project_team5/blob/experiment/experiments/data/data_preprocessing.md)
- [v3 데이터 구성](https://github.com/wjdalsdb456/codeit16_beginner_project_team5/blob/experiment/experiments/data/data_preprocessing_v3.md)
- [v2 오류 탐색 및 v4 구성 과정](https://github.com/wjdalsdb456/codeit16_beginner_project_team5/blob/experiment/experiments/data/v2_to_v4.md)
- [v5 데이터 선별 및 구성](https://github.com/wjdalsdb456/codeit16_beginner_project_team5/blob/experiment/experiments/data/v5_data_selection.md)


## 데이터 출처

- 기본 제공 알약 이미지
- [AI Hub 경구약제 이미지 데이터](https://aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&dataSetSn=576)
