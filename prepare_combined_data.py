# %%
from pathlib import Path
import json
import unicodedata


# %%
# 한글 폴더 이름의 문자 표현을 통일해서 찾기
def find_folder(parent, name):
    target_name = unicodedata.normalize("NFC", name)

    matches = [
        path for path in parent.iterdir()
        if path.is_dir()
        and unicodedata.normalize("NFC", path.name) == target_name
    ]

    if len(matches) != 1:
        raise FileNotFoundError(
            f"폴더를 찾을 수 없거나 여러 개입니다: {parent} / {name}"
        )

    return matches[0]


# %%
# 데이터 경로
project_dir = Path(__file__).resolve().parent

data_dir = find_folder(project_dir, "최종_선별_데이터")
project1_dir = data_dir / "project1_data"
aihub_dir = data_dir / "1.Training"

project1_annotations_dir = project1_dir / "train_annotations"
aihub_annotations_dir = find_folder(aihub_dir, "라벨링데이터")

for folder in [project1_annotations_dir, aihub_annotations_dir]:
    if not folder.is_dir():
        raise FileNotFoundError(f"라벨 폴더를 찾을 수 없습니다: {folder}")

print("기본 데이터 라벨:", project1_annotations_dir)
print("AI Hub 라벨:", aihub_annotations_dir)


# %%
# 기본 데이터: category_id에서 원래 약 번호 수집
project1_class_ids = set()

for annotation_path in project1_annotations_dir.rglob("*.json"):
    with open(annotation_path, encoding="utf-8-sig") as file:
        annotation_data = json.load(file)

    for annotation in annotation_data["annotations"]:
        project1_class_ids.add(int(annotation["category_id"]))


# %%
# AI Hub 데이터: dl_mapping_code에서 원래 약 번호 수집
aihub_class_ids = set()

for annotation_path in aihub_annotations_dir.rglob("*.json"):
    with open(annotation_path, encoding="utf-8-sig") as file:
        annotation_data = json.load(file)

    for image_info in annotation_data["images"]:
        mapping_code = image_info["dl_mapping_code"]

        if not mapping_code.startswith("K-"):
            raise ValueError(
                f"약 번호 형식 확인 필요: {annotation_path}, {mapping_code}"
            )

        aihub_class_ids.add(int(mapping_code.removeprefix("K-")))


# %%
# 원래 약 번호를 오름차순으로 정렬해 YOLO 번호 연결
original_class_ids = sorted(project1_class_ids | aihub_class_ids)

if not original_class_ids:
    raise ValueError("라벨에서 약 번호를 찾지 못했습니다.")

class_to_id = {
    original_id: class_id
    for class_id, original_id in enumerate(original_class_ids)
}

id_to_class = {
    class_id: original_id
    for original_id, class_id in class_to_id.items()
}

print("\n기본 데이터 약 종류:", len(project1_class_ids), "종")
print("AI Hub 약 종류:", len(aihub_class_ids), "종")
print("합친 약 종류:", len(original_class_ids), "종")
print("번호 연결 예시:", list(class_to_id.items())[:5])


# %%
# 원래 약 번호 ↔ YOLO 번호 연결표 저장
class_mapping_path = data_dir / "class_map.json"

# 기존 연결표는 덮어쓰지 않음
if class_mapping_path.exists():
    raise FileExistsError(
        f"이미 클래스 연결표가 있습니다: {class_mapping_path}"
    )

with open(class_mapping_path, "w", encoding="utf-8") as file:
    json.dump(
        {
            "original_to_yolo": class_to_id,
            "yolo_to_original": id_to_class,
        },
        file,
        ensure_ascii=False,
        indent=2,
    )

print("\n클래스 연결표 저장:", class_mapping_path)
