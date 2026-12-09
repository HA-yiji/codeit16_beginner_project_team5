# %%
from pathlib import Path

import pandas as pd

# 이 파이썬 파일이 있는 저장소 폴더
project_dir = Path(__file__).resolve().parent

# 데이터 폴더와 공통 분할 CSV
data_dir = project_dir / "ai-16-object-detection" / "sprint_ai_project1_data"
split_csv_path = project_dir / "dataset_split.csv"

# 공통 분할 읽기
image_df = pd.read_csv(split_csv_path)

# 분할별 이미지 수 확인
print(image_df["split"].value_counts())

# %%
# CSV 기준으로 학습·검증·제외 데이터 구분
train_df = image_df[image_df["split"] == "train"].copy()
val_df = image_df[image_df["split"] == "val"].copy()

# 데이터 폴더를 기준으로 실제 이미지 경로 만들기
image_df["full_image_path"] = image_df["image_path"].apply(
    lambda image_path: data_dir / image_path
)

# 실제 이미지 파일이 없는 행 찾기
missing_image_df = image_df[
    ~image_df["full_image_path"].apply(lambda image_path: image_path.is_file())
]

print("학습 이미지:", len(train_df))
print("검증 이미지:", len(val_df))
print("찾지 못한 이미지:", len(missing_image_df))

if not missing_image_df.empty:
    print(missing_image_df[["image_path", "split"]].head())


# %%
import json

# 원본 JSON 라벨 폴더
train_annotations_dir = data_dir / "train_annotations"

# 원본 약 ID 모으기
original_class_ids = set()

for annotation_path in train_annotations_dir.rglob("*.json"):
    with open(annotation_path, encoding="utf-8") as f:
        annotation_data = json.load(f)

    for annotation in annotation_data["annotations"]:
        original_class_ids.add(annotation["category_id"])

# 약 ID를 작은 순서대로 정렬
class_names = sorted(original_class_ids)

# 원본 약 ID → YOLO 클래스 번호
class_to_id = {
    original_id: class_id
    for class_id, original_id in enumerate(class_names)
}

# YOLO 클래스 번호 → 원본 약 ID
id_to_class = {
    class_id: original_id
    for original_id, class_id in class_to_id.items()
}

num_classes = len(class_names)

print("약 종류 수:", num_classes)
print("번호 연결 예시:", list(class_to_id.items())[:5])

# %%
import shutil

# YOLO 변환 결과 폴더
yolo_data_dir = project_dir / "yolo_data"
train_images_dir = data_dir / "train_images"
train_annotations_dir = data_dir / "train_annotations"

# 이미지 파일명별로 annotation 모으기
annotations_by_image = {}

for annotation_path in train_annotations_dir.rglob("*.json"):
    with open(annotation_path, encoding="utf-8") as f:
        annotation_data = json.load(f)

    for image_info in annotation_data["images"]:
        file_name = image_info["file_name"]
        image_id = image_info["id"]

        if file_name not in annotations_by_image:
            annotations_by_image[file_name] = {
                "width": image_info["width"],
                "height": image_info["height"],
                "annotations": []
            }

        # 해당 이미지에 연결된 알약 정답 추가
        for annotation in annotation_data["annotations"]:
            if annotation["image_id"] == image_id:
                annotations_by_image[file_name]["annotations"].append(
                    annotation
                )

print("라벨이 있는 이미지:", len(annotations_by_image))

# %%
# 기존 결과를 실수로 덮어쓰지 않도록 확인
if yolo_data_dir.exists():
    raise FileExistsError(
        f"이미 결과 폴더가 있습니다: {yolo_data_dir}"
    )

# CSV에 있는 학습·검증 이미지만 사용
selected_df = image_df[
    image_df["split"].isin(["train", "val"])
].copy()

# 변환 전에 이미지와 라벨이 있는지 확인
for _, row in selected_df.iterrows():
    source_image_path = data_dir / row["image_path"]
    file_name = source_image_path.name

    if not source_image_path.is_file():
        raise FileNotFoundError(
            f"이미지를 찾을 수 없습니다: {source_image_path}"
        )

    if file_name not in annotations_by_image:
        raise ValueError(
            f"이미지에 연결된 라벨이 없습니다: {file_name}"
        )

    image_info = annotations_by_image[file_name]

    if not image_info["annotations"]:
        raise ValueError(
            f"알약 정답이 비어 있습니다: {file_name}"
        )

    image_width = image_info["width"]
    image_height = image_info["height"]

    for annotation in image_info["annotations"]:
        bbox = annotation.get("bbox")

        if not isinstance(bbox, list) or len(bbox) != 4:
            raise ValueError(
                f"bbox 형식이 잘못됐습니다: {file_name}, {bbox}"
            )

        x, y, width, height = bbox

        if (
            width <= 0 or height <= 0
            or x < 0 or y < 0
            or x + width > image_width
            or y + height > image_height
        ):
            raise ValueError(
                f"bbox가 이미지 범위를 벗어났습니다: "
                f"{file_name}, {bbox}"
            )

print("이미지와 bbox 기본 검사 완료")

# %%
# 학습·검증 이미지와 YOLO 라벨 만들기
for _, row in selected_df.iterrows():
    split = row["split"]
    source_image_path = data_dir / row["image_path"]
    file_name = source_image_path.name

    output_images_dir = yolo_data_dir / "images" / split
    output_labels_dir = yolo_data_dir / "labels" / split

    output_images_dir.mkdir(parents=True, exist_ok=True)
    output_labels_dir.mkdir(parents=True, exist_ok=True)

    image_info = annotations_by_image[file_name]
    image_width = image_info["width"]
    image_height = image_info["height"]

    label_lines = []

    for annotation in image_info["annotations"]:
        original_id = annotation["category_id"]
        class_id = class_to_id[original_id]

        x, y, width, height = annotation["bbox"]

        # YOLO 형식: 중심 좌표와 크기를 0~1 비율로 변환
        x_center = (x + width / 2) / image_width
        y_center = (y + height / 2) / image_height
        norm_width = width / image_width
        norm_height = height / image_height

        label_lines.append(
            f"{class_id} {x_center:.6f} {y_center:.6f} "
            f"{norm_width:.6f} {norm_height:.6f}"
        )

    # 이미지 복사
    shutil.copy2(source_image_path, output_images_dir / file_name)

    # 이미지와 이름이 같은 TXT 파일 저장
    label_path = output_labels_dir / f"{source_image_path.stem}.txt"
    label_path.write_text(
        "\n".join(label_lines) + "\n",
        encoding="utf-8"
    )

print("YOLO 이미지·라벨 변환 완료")

# %%
# 원본 약 ID ↔ YOLO 클래스 번호 저장
class_mapping_path = yolo_data_dir / "class_map.json"

with open(class_mapping_path, "w", encoding="utf-8") as f:
    json.dump(
        {
            "original_to_yolo": class_to_id,
            "yolo_to_original": id_to_class
        },
        f,
        ensure_ascii=False,
        indent=2
    )

# YOLO 데이터 설정 저장
# JSON은 YAML에서도 읽을 수 있는 형식이므로 별도 YAML 패키지 없이 저장
data_yaml_path = yolo_data_dir / "data.yaml"

with open(data_yaml_path, "w", encoding="utf-8") as f:
    json.dump(
        {
            "path": str(yolo_data_dir.resolve()),
            "train": "images/train",
            "val": "images/val",
            "names": {
                class_id: str(original_id)
                for class_id, original_id in id_to_class.items()
            }
        },
        f,
        ensure_ascii=False,
        indent=2
    )

print("클래스 연결표:", class_mapping_path)
print("YOLO 데이터 설정:", data_yaml_path)