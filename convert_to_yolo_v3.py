# %%
from pathlib import Path
from collections import defaultdict
import csv
import json
import shutil
import unicodedata


# %%
# 맥에서 옮긴 한글 경로 찾기
def normalized_name(name):
    return unicodedata.normalize("NFC", name)


def find_child(parent, name):
    matches = [
        path for path in parent.iterdir()
        if normalized_name(path.name) == normalized_name(name)
    ]

    if len(matches) != 1:
        raise FileNotFoundError(
            f"경로를 찾을 수 없거나 여러 개입니다: {parent} / {name}"
        )

    return matches[0]


def resolve_relative_path(root, relative_path):
    path = root

    for part in Path(relative_path.replace("\\", "/")).parts:
        path = find_child(path, part)

    return path


# %%
# 경로 설정
project_dir = Path(__file__).resolve().parent
extract_dir = find_child(project_dir, "v3_새로풀기")
data_dir = find_child(extract_dir, "v3_선별_데이터")

project1_dir = find_child(data_dir, "project1_data")
aihub_dir = find_child(data_dir, "1.Training")

project1_annotations_dir = find_child(
    project1_dir, "train_annotations"
)
aihub_annotations_dir = find_child(
    aihub_dir, "라벨링데이터"
)

split_csv_path = find_child(data_dir, "dataset_split_v3.csv")
v2_yolo_dir = find_child(project_dir, "combined_yolo_data")
class_mapping_path = find_child(v2_yolo_dir, "class_map.json")

output_dir = project_dir / "combined_yolo_data_v3"

if output_dir.exists():
    raise FileExistsError(
        f"결과 폴더가 이미 있습니다. 덮어쓰기를 중단합니다: {output_dir}"
    )


# %%
# 클래스 연결표 읽기
with open(class_mapping_path, encoding="utf-8") as file:
    class_mapping = json.load(file)

# JSON에서 딕셔너리의 키는 문자열로 저장됨
class_to_id = {
    int(original_id): int(class_id)
    for original_id, class_id
    in class_mapping["original_to_yolo"].items()
}

id_to_class = {
    class_id: original_id
    for original_id, class_id in class_to_id.items()
}

print("클래스 수:", len(class_to_id), "종")


# %%
# split CSV 읽기
with open(split_csv_path, encoding="utf-8-sig", newline="") as file:
    image_rows = list(csv.DictReader(file))

if not image_rows:
    raise ValueError("split CSV가 비어 있습니다.")

print("CSV 이미지 수:", len(image_rows))


# %%
# 출처와 이미지 파일명을 기준으로 정답 모으기
annotations_by_image = defaultdict(list)


def load_annotations(annotation_dir, source):
    for annotation_path in annotation_dir.rglob("*.json"):
        with open(annotation_path, encoding="utf-8-sig") as file:
            annotation_data = json.load(file)

        images_by_id = {
            image_info["id"]: image_info
            for image_info in annotation_data["images"]
        }

        for annotation in annotation_data["annotations"]:
            image_id = annotation["image_id"]

            if image_id not in images_by_id:
                raise ValueError(
                    f"JSON 안에서 이미지 ID를 찾을 수 없습니다: {annotation_path}"
                )

            image_info = images_by_id[image_id]
            file_name = Path(image_info["file_name"]).name

            if source == "project1":
                original_id = int(annotation["category_id"])
            else:
                mapping_code = image_info["dl_mapping_code"]

                if not mapping_code.startswith("K-"):
                    raise ValueError(
                        f"약 번호 형식을 확인하세요: {annotation_path}"
                    )

                original_id = int(mapping_code.removeprefix("K-"))

            annotations_by_image[(source, file_name)].append({
                "original_id": original_id,
                "bbox": annotation["bbox"],
                "width": image_info["width"],
                "height": image_info["height"],
            })


load_annotations(project1_annotations_dir, "project1")
load_annotations(aihub_annotations_dir, "aihub")

print("정답이 연결된 이미지:", len(annotations_by_image), "장")


# %%
# 복사와 변환 전에 이미지·정답 검사
prepared_rows = []
seen_names = set()

for row in image_rows:
    relative_path = row["image_path"]
    split = row["split"].strip()

    if split not in ("train", "val"):
        raise ValueError(f"잘못된 split 값입니다: {split}")

    source_image_path = resolve_relative_path(data_dir, relative_path)

    if not source_image_path.is_file():
        raise FileNotFoundError(f"이미지가 없습니다: {source_image_path}")

    # 같은 파일명이 있으면 YOLO 결과에서 덮어쓸 수 있음
    file_name = source_image_path.name

    if file_name in seen_names:
        raise ValueError(f"중복된 이미지 파일명입니다: {file_name}")

    seen_names.add(file_name)

    first_part = Path(relative_path.replace("\\", "/")).parts[0]

    if first_part == "project1_data":
        source ="project1"
    elif first_part == "1.Training":
        source = "aihub"
    else:
        raise ValueError(f"알 수 없는 데이터 출처입니다: {relative_path}")

    # 출처와 파일명으로 이 이미지의 정답 찾기
    annotations = annotations_by_image.get((source, file_name))

    if not annotations:
        raise ValueError(f"이미지에 연결된 정답이 없습니다: {source_image_path}")

    label_lines = []

    for annotation in annotations:
        original_id = annotation["original_id"]

        if original_id not in class_to_id:
            raise ValueError(f"연결표에 없는 약 번호입니다: {original_id}")

        class_id = class_to_id[original_id]
        image_width = annotation["width"]
        image_height = annotation["height"]
        bbox = annotation["bbox"]

        if not isinstance(bbox, list) or len(bbox) != 4:
            raise ValueError(f"bbox 형식이 잘못됐습니다: {file_name}, {bbox}")

        x, y, width, height = bbox

        if (
            image_width <= 0 or image_height <= 0
            or width <= 0 or height <= 0
            or x < 0 or y < 0
            or x + width > image_width
            or y + height > image_height
        ):
            raise ValueError(f"bbox 범위를 확인하세요: {file_name}, {bbox}")

        # 픽셀 단위 XYWH → 정규화된 YOLO 중심 좌표와 크기
        x_center = (x + width / 2) / image_width
        y_center = (y + height / 2) / image_height
        norm_width = width / image_width
        norm_height = height / image_height

        label_lines.append(
            f"{class_id} {x_center:.6f} {y_center:.6f} "
            f"{norm_width:.6f} {norm_height:.6f}"
        )

    prepared_rows.append({
        "image_path": source_image_path,
        "split": split,
        "label_lines": label_lines,
    })


# %%
# 검사 결과
print("검사 완료 이미지:", len(prepared_rows), "장")

train_count = sum(row["split"] == "train" for row in prepared_rows)
val_count = sum(row["split"] == "val" for row in prepared_rows)

print("train:", train_count, "장")
print("val:", val_count, "장")


# %%
# 이미지 복사 및 YOLO 라벨 저장
for row in prepared_rows:
    image_path = row["image_path"]
    split = row["split"]

    images_dir = output_dir / "images" / split
    labels_dir = output_dir / "labels" / split

    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    shutil.copy2(image_path, images_dir / image_path.name)

    label_path = labels_dir / f"{image_path.stem}.txt"
    label_path.write_text(
        "\n".join(row["label_lines"]) + "\n",
        encoding="utf-8",
    )


# %%
# 클래스 연결표 복사
shutil.copy2(class_mapping_path, output_dir / "class_map.json")

# YOLO 데이터 설정 파일 생성
data_yaml_path = output_dir / "data.yaml"

with open(data_yaml_path, "w", encoding="utf-8") as file:
    json.dump(
        {
            "path": str(output_dir.resolve()),
            "train": "images/train",
            "val": "images/val",
            "names": {
                class_id: str(original_id)
                for class_id, original_id in id_to_class.items()
            },
        },
        file,
        ensure_ascii=False,
        indent=2,
    )

print("\nYOLO 변환 완료:", output_dir)
print("데이터 설정 파일:", data_yaml_path)