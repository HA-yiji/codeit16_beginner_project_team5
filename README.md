# 🚀 `model/yolo` — One-Stage YOLO 통합 학습 · 정밀 오류 분석 · 시각화

> 📌 **기준 환경**: `datasets_v4` (118클래스, 원본 976×1280) · **공식 지표**: `mAP75–95`

여러 버전의 YOLO 모델을 명령어 하나로 편하게 학습하고, 모델이 틀린 알약을 픽셀 단위로 분석·시각화까지 한 번에 끝낼 수 있는 메인 실험 브랜치예요.

---

## 📁 폴더 구성

| 폴더 | 어떤 파일이 들어있나요? |
| :--- | :--- |
| **`yolo/`** | YOLO 통합 학습·정밀 튜닝 코드(`pill_yolo_combined.py`, `precision.py`), 사용 설명서, 단독 제출 CSV 4종 |
| **`analysis/`** | 모델 간 1:1 정밀 오류 분석기(`pill_error_analysis.py`), 사용법, Matplotlib 차트 생성 코드 |
| **`visualization/charts/`** | 단일 모델 비교, 오류 진단, 구조 변형 비교, WBF 진화 차트와 프로젝트 기술 스택 이미지 |

---

## ✨ 코드 특징

- 🧩 **YOLO 버전 고민 없이 명령어 하나로 끝내요**
  YOLO11이든 YOLO26이든 복잡한 세팅 없이 `--model` 이름만 적어주면 돼요. 가중치 자동 다운로드부터 원본 `976×1280` 학습, 공식 COCO 채점, Test `submission.csv` 생성까지 한 번에 돌아가요.
- 📈 **실험 지표가 자동으로 차곡차곡 쌓여요**
  학습을 돌릴 때마다 공식 `mAP75–95`, `AP95`, `Precision`, `Recall`과 하이퍼파라미터(`config.json`), 검증 예측 캐시가 체계적으로 누적돼요. 나중에 어떤 설정이 제일 좋았는지 한눈에 비교하기 편해요.
- 📊 **시각화 보고서까지 한 번에 뽑아줘요**
  과적합 학습 곡선 HTML 보고서부터 틀린 알약을 6배 확대해 비교하는 정밀 오류 리포트, 발표용 Matplotlib 차트까지 명령어 한 줄로 깔끔하게 추출할 수 있어요.

---

## ⚡ 빠른 실행

```bash
# YOLO 통합 학습 (--model 이름만 바꿔서 바로 실행해요)
python yolo/pill_yolo_combined_precision.py --dataset-dir ./datasets_v4 --model yolo11m --image-size original --epochs 100 --device cuda:0

# 모델 간 정밀 오류 분석 및 HTML 보고서 추출
python analysis/pill_error_analysis.py --expected-val 326 --model A=<실행폴더A> --model B=<실행폴더B> --use-cached-predictions
```
*(자세한 옵션은 `yolo/`와 `analysis/` 폴더 안의 설명서 `.md`에서 확인할 수 있어요.)*
