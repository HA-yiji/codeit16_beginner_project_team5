from pathlib import Path
import unicodedata

import cv2
import numpy as np


project_dir = Path(__file__).resolve().parent

# 한글 이름의 문자 표현 차이를 고려해서 폴더 찾기
data_folders = [
    path for path in project_dir.iterdir()
    if path.is_dir()
    and unicodedata.normalize("NFC", path.name) == "최종_선별_데이터"
]

if len(data_folders) != 1:
    raise ValueError("최종_선별_데이터 폴더를 한 개 찾지 못했습니다.")

data_dir = project_dir / "combined_yolo_data" / "images"
image_paths = list(data_dir.rglob("*.png"))

failed_images = []

for index, image_path in enumerate(image_paths, start=1):
    try:
        # 한글 경로에서도 이미지 파일을 읽을 수 있도록 처리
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