from pathlib import Path
import unicodedata

import cv2
import numpy as np


project_dir = Path(__file__).resolve().parent
extract_dir = project_dir / "v3_새로풀기"

# 압축을 푼 v3 데이터 폴더 찾기
v3_folders = [
    path for path in extract_dir.iterdir()
    if path.is_dir()
    and unicodedata.normalize("NFC", path.name) == "v3_선별_데이터"
]

if len(v3_folders) != 1:
    raise ValueError("v3 데이터 폴더를 한 개 찾지 못했습니다.")

image_paths = list(v3_folders[0].rglob("*.png"))
failed_images = []

for index, image_path in enumerate(image_paths, start=1):
    try:
        image_bytes = np.fromfile(image_path, dtype=np.uint8)
        image = cv2.imdecode(image_bytes, cv2.IMREAD_COLOR)

        if image is None:
            failed_images.append(str(image_path))

    except Exception as error:
        failed_images.append(f"{image_path} — {error}")

    if index % 200 == 0:
        print(f"검사 중: {index}/{len(image_paths)}장")

print("\n전체 이미지:", len(image_paths), "장")
print("읽기 실패:", len(failed_images), "장")

for path in failed_images[:10]:
    print(path)