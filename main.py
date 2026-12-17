"""설정을 바꾸고 실행: python main.py"""
import csv
import json
from pathlib import Path

from PIL import Image
import torch
from models import yolo, rcnn
from models.wbf import wbf_fuse_image

# 각자 환경에 맞게 수정하세요.
IMAGE_DIR = None
YOLO_26M_A = None
YOLO_26M_B = None
YOLO_12M = None
CASCADE_WEIGHTS = None
OUTPUT_CSV = 'ensemble_predictions.csv'


def main():
    if any(value is None for value in (IMAGE_DIR, YOLO_26M_A, YOLO_26M_B, YOLO_12M, CASCADE_WEIGHTS)):
        raise ValueError('main.py 상단의 이미지 폴더와 네 가중치 경로를 입력하세요.')
    root = Path(__file__).resolve().parent
    paths = sorted(p.resolve() for p in Path(IMAGE_DIR).iterdir()
                   if p.is_file() and p.suffix.lower() in {'.png', '.jpg', '.jpeg'})
    if not paths:
        raise ValueError('이미지 폴더에 PNG 또는 JPG 파일이 없습니다.')
    weights = [Path(p).expanduser().resolve() for p in (YOLO_26M_A, YOLO_26M_B, YOLO_12M, CASCADE_WEIGHTS)]
    for path in weights:
        if not path.is_file():
            raise FileNotFoundError(f'가중치 파일 없음: {path}')
    class_map = json.loads((root / 'models' / 'class_map.json').read_text(encoding='utf-8-sig'))
    class_ids = {int(k): str(v) for k, v in class_map['yolo_to_original'].items()}
    cascade_config = json.loads((root / 'models' / 'cascade_config.json').read_text(encoding='utf-8'))
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    yolo_device = 0 if device.startswith('cuda') else 'cpu'
    maps = []
    for path, size, batch in zip(weights[:3], [1280, 1280, 640], [4, 4, 8]):
        print(f'YOLO 추론: {path}', flush=True)
        maps.append(yolo.predict(paths, path, size, batch, yolo_device, class_ids))
    print('Cascade 추론 중...', flush=True)
    maps.append(rcnn.predict(paths, weights[3], class_ids, cascade_config, device))
    expected = {str(path) for path in paths}
    if any(set(m) != expected for m in maps):
        raise ValueError('모델의 추론 이미지 목록이 일치하지 않습니다.')
    with Path(OUTPUT_CSV).open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['image', 'category_id', 'bbox_x', 'bbox_y', 'bbox_w', 'bbox_h', 'score'])
        for path in paths:
            with Image.open(path) as image:
                width, height = image.size
            fused = wbf_fuse_image([m[str(path)] for m in maps], [1, 1, 1, 1], width, height, iou_thr=0.55)
            for obj in fused:
                x1, y1, x2, y2 = obj['xyxy']
                writer.writerow([path.name, obj['category_id'], x1, y1, x2-x1, y2-y1, obj['score']])
    print(f'완료: {Path(OUTPUT_CSV).resolve()}')


if __name__ == '__main__':
    main()
