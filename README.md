# 💊 Pill Object Detection Project

---

## 📌 프로젝트 개요

---

이 프로젝트는 다양한 배경과 각도의 이미지에서, 한 이미지에 놓인 여러 알약의 위치와 종류를 다양한 Object Detection 모델을 활용하여 객체 탐지 및 클래스 예측 모델을 구현하는 프로젝트 입니다.

### 프로젝트 목표

- 이미지에 포함된 알약의 위치와 종류 탐지
- 추가 데이터 선별과 라벨 오류 검사를 통한 데이터셋 구성
- 모델, 학습 조건, 이미지 크기와 데이터 증강 비교
- 여러 모델의 예측을 결합한 앙상블 실험

---

## 👥 팀원 및 역할

| 이름 | 담당 업무 | 협업 일지 |
| --- | --- | --- |
| 하이지 | PM, 실험 관리, 기술 문서화, 모델 학습·실험 | [노션협업일지](https://app.notion.com/p/5-431e9d9ab05180cbb513c3ef0687255e) |
| 박성호 | 모델 학습·구조 실험 및 실험 관리, 앙상블 추론·결과 분석, 검증·오류 분석 및 시각화, 기술 문서화 | [노션협업일지](https://app.notion.com/p/sung-ho-826/_Daliy_-4310dfc7f73680dd8cd0f05ddc2900c0) |
| 서상재 | 모델 조사, 데이터 구조 분석, 기술 연구 및 문서화 | [노션협업일지](https://app.notion.com/p/Daily-4327ebeb745780db8fcece96eb157a58) |
| 최재혁 | 데이터 오류 검사, 모델 학습·실험 | [노션협업일지](https://app.notion.com/p/Daily-614ec1a522fb83c2b025810800dce183) |
| 유정민 | 데이터셋 구축·정제·버전관리, 모델 학습·조건 비교 및 실험 관리, 앙상블 추론·결과 분석, 기술 문서화 | [노션협업일지](https://app.notion.com/p/_Daily-42c259dfc82e80149b0ffa33b17a0252) |
---
## 📑 프로젝트 결과물

- [최종 보고서 (PDF)](./docs/team5_final_report.pdf)
- [최종 발표 자료 (PDF)](./docs/team5_presentation.pdf)
---
## 📂 저장소 구성

### 1. 최종 실행 코드 (main)
```text
main                              # 프로젝트 전체 안내 및 최종 앙상블
├── README.md                     # 프로젝트 소개
├── ENSEMBLE_GUIDE.md             # 앙상블 사용 설명서
├── main.py                       # 학습 및 앙상블 실행
└── models/
    ├── __init__.py
    ├── train.py                  # 모델 학습
    ├── yolo.py                   # YOLO 추론
    ├── rcnn.py                   # Cascade R-CNN 추론
    ├── cascade_rcnn.py           # Cascade 모델 구조 및 학습
    ├── wbf.py                    # 예측 박스 결합
    ├── class_map.json            # 클래스 번호 연결표
    └── cascade_config.json       # Cascade 모델 설정
docs/
├── README.md                     #폴더 소개
├── presentation.pdf              #최종 발표자료
└── final_report.pdf              #최종 보고서
```

### 2. 데이터 구성 및 모델별 실험 (Branches)

```text
prepare/data                      # 데이터 구성
├── README.md                    # 데이터셋 안내 및 사용 방법
├── data_preparation.ipynb        # 데이터 선별 및 구성
├── dataset_split_v4.csv          # v4 학습·검증 분할표
├── v2_preprocessing.md           # v2 데이터 선별 및 분할 과정
├── v3_preprocessing.md           # v3 학습 데이터 추가 과정
├── v4_preprocessing.md           # v4 오류 탐색 및 정제 과정
└── v5_preprocessing.md           # v5 추가 데이터 구성 과정
model/yolo                        # YOLO 실험
├── yolo/                         # YOLO 학습 및 제출 결과
├── analysis/                     # 오류 분석
└── visualization/charts/         # 분석 그래프
model/rcnn                        # R-CNN 실험
├── faster_rcnn/                  # Faster R-CNN
└── cascade_rcnn/                 # Cascade R-CNN
model/ensemble                    # 앙상블 실험
└── ensemble/                     # WBF 및 앙상블 제출 결과
```
---

## 🗂️ 데이터셋 구성

### 데이터 출처

- [AI Hub 데이터](https://aihub.or.kr/aihubdata/data/view.do?currMenu=115&topMenu=100&dataSetSn=576)

### 데이터 전처리 안내

알약 이미지 학습을 위해 다음 과정을 거쳐 데이터셋을 구성했습니다.

1. **데이터 연결:** 이미지와 어노테이션을 연결하고 약 번호 통일
2. **오류 검사:** 유효하지 않은 박스와 라벨 오류 후보 확인
3. **데이터 선별 및 분할:** 클래스별 이미지 수를 고려해 선별하고, 알약 조합 단위로 학습·검증 분할
4. **학습 형식 변환:** 약 번호와 박스 좌표를 모델 학습에 맞게 변환

자세한 데이터 구성 과정은 [데이터셋 구성 및 전처리 안내](https://github.com/HA-yiji/codeit16_beginner_project_team5/tree/prepare/data)에서 확인할 수 있습니다.

---

## 🔬 모델 학습 및 실험

### 최종 모델

YOLO26m 두 모델, YOLO12m, Cascade R-CNN의 예측을 WBF로 1:1:1:1 결합


### 주요 실험

| 실험 | 목적 |
| --- | --- |
| 데이터셋 비교 | 데이터 추가와 오류 후보 제외에 따른 변화 확인 |
| 모델 비교 | YOLO 및 R-CNN 계열의 탐지 결과 비교 |
| 학습 조건 비교 | 학습률과 에폭 설정에 따른 결과 확인 |
| 이미지 크기 비교 | 해상도에 따른 탐지 성능과 학습 비용 비교 |
| 데이터 증강 비교 | 반전, 회전, 색상 변화 및 모자이크 영향 확인 |
| WBF 앙상블 | 여러 모델의 예측 박스를 결합해 결과 비교 |

---
## ⚙️ 실행 방법

데이터 준비, 모델 학습 및 앙상블 실행 방법은
[앙상블 사용 설명서](ENSEMBLE_GUIDE.md)를 참고해 주세요.

---

