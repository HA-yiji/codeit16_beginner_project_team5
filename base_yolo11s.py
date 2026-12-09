from pathlib import Path

import torch
from ultralytics import YOLO


def main():
    # 프로젝트 폴더와 데이터 설정 파일
    project_dir = Path(__file__).resolve().parent
    data_yaml_path = project_dir / "yolo_data" / "data.yaml"

    if not data_yaml_path.is_file():
        raise FileNotFoundError(f"데이터 설정 파일이 없습니다: {data_yaml_path}")

    # GPU 확인
    if not torch.cuda.is_available():
        raise RuntimeError("GPU를 사용할 수 없습니다. PyTorch의 CUDA 설정을 확인하세요.")

    device = 0
    print("GPU:", torch.cuda.get_device_name(device))

    # 사전학습된 모델 불러오기
    model_name = "yolo11s"
    model = YOLO(f"{model_name}.pt")

    # 빠르게 동작과 결과를 확인하기 위한 첫 실험
    results = model.train(
        data=str(data_yaml_path),
        device=device,
        epochs=30,
    )

    print("학습 완료")
    print("결과 저장 폴더:", results.save_dir)


if __name__ == "__main__":
    main()

# %%
from pathlib import Path
from ultralytics import YOLO

best_weights = Path(r"C:\Users\user\codeit\runs\detect\train\weights\best.pt")
data_yaml_path = Path(
    r"C:\Users\user\codeit\codeit16_beginner_project_team5\yolo_data\data.yaml"
)

model = YOLO(str(best_weights))

metrics = model.val(
    data=str(data_yaml_path),
    device=0,
    workers=0,
)

print("mAP@0.75:0.95:", metrics.box.all_ap[:, 5:].mean())
# %%
from pathlib import Path

import matplotlib.pyplot as plt
from ultralytics import YOLO

# 학습한 모델 불러오기
best_weights = Path(r"C:\Users\user\codeit\runs\detect\train\weights\best.pt")
model = YOLO(str(best_weights))

# 검증 이미지 중 앞에서 3장 선택
val_images_dir = Path(
    r"C:\Users\user\codeit\codeit16_beginner_project_team5\yolo_data\images\val"
)
image_paths = sorted(val_images_dir.glob("*.png"))[:3]

# 예측하고 이미지로 표시
for image_path in image_paths:
    results = model.predict(source=str(image_path), device=0, verbose=False)

    # 예측 박스와 클래스 번호를 이미지에 그리기
    plotted_image = results[0].plot()

    plt.figure(figsize=(10, 10))
    plt.imshow(plotted_image[..., ::-1])  # BGR → RGB
    plt.title(image_path.name)
    plt.axis("off")
    plt.show()
# %%
from pathlib import Path
from collections import Counter

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import pandas as pd
from PIL import Image
from ultralytics import YOLO


# 경로 설정
project_dir = Path(
    r"C:\Users\user\codeit\codeit16_beginner_project_team5"
)

best_weights = Path(
    r"C:\Users\user\codeit\runs\detect\train\weights\best.pt"
)

data_yaml_path = project_dir / "yolo_data" / "data.yaml"
val_images_dir = project_dir / "yolo_data" / "images" / "val"
val_labels_dir = project_dir / "yolo_data" / "labels" / "val"

model = YOLO(str(best_weights))


# 1. 정답과 예측 나란히 보기
image_paths = sorted(val_images_dir.glob("*.png"))[:3]

for image_path in image_paths:
    label_path = val_labels_dir / f"{image_path.stem}.txt"

    # 원본 이미지 읽기
    with Image.open(image_path) as original_image:
        image = original_image.convert("RGB")

    image_width, image_height = image.size

    # 예측 결과
    prediction = model.predict(
        source=str(image_path),
        device=0,
        verbose=False,
    )[0]

    fig, axes = plt.subplots(1, 2, figsize=(16, 8))

    # 왼쪽: 정답
    axes[0].imshow(image)
    axes[0].set_title(f"정답: {image_path.name}")

    with open(label_path, encoding="utf-8") as file:
        for line in file:
            values = line.split()

            class_id = int(values[0])
            x_center, y_center, width, height = map(float, values[1:])

            # 정규화된 YOLO 좌표를 픽셀 좌표로 변환
            x_min = (x_center - width / 2) * image_width
            y_min = (y_center - height / 2) * image_height
            box_width = width * image_width
            box_height = height * image_height

            box = patches.Rectangle(
                (x_min, y_min),
                box_width,
                box_height,
                linewidth=2,
                edgecolor="lime",
                facecolor="none",
            )
            axes[0].add_patch(box)

            # 모델에 저장된 이름은 원래 약 번호
            class_name = model.names[class_id]
            axes[0].text(
                x_min,
                y_min,
                str(class_name),
                color="black",
                backgroundcolor="lime",
            )

    # 오른쪽: 예측
    plotted_image = prediction.plot()
    axes[1].imshow(plotted_image[..., ::-1])
    axes[1].set_title(f"예측: {image_path.name}")

    for ax in axes:
        ax.axis("off")

    plt.tight_layout()
    plt.show()


# 2. 클래스별 성능 확인
metrics = model.val(
    data=str(data_yaml_path),
    device=0,
    workers=0,
)

# 검증 라벨에 있는 클래스별 알약 개수 세기
val_class_counts = Counter()

for label_path in val_labels_dir.glob("*.txt"):
    with open(label_path, encoding="utf-8") as file:
        for line in file:
            values = line.split()
            if values:
                class_id = int(values[0])
                val_class_counts[class_id] += 1

# 검증에 실제 등장한 클래스별 AP 정리
class_results = []

for row_index, class_id in enumerate(metrics.box.ap_class_index):
    class_id = int(class_id)

    class_results.append({
        "약 번호": model.names[class_id],
        "검증 정답 개수": val_class_counts[class_id],
        "mAP@0.75:0.95": metrics.box.all_ap[row_index, 5:].mean(),
    })

class_results_df = pd.DataFrame(class_results)
class_results_df = class_results_df.sort_values("mAP@0.75:0.95")

print("\n클래스별 성능 — 점수가 낮은 순서")
print(class_results_df.to_string(index=False))