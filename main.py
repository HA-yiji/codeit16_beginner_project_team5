"""설정을 바꾸고 실행: python main.py"""
import csv
import json
from pathlib import Path

from PIL import Image
import torch
from models import yolo, rcnn
from models.wbf import wbf_fuse_image

# 1에폭 연결 확인: 데이터와 사전학습 가중치 경로를 입력하세요.
TRAIN_FIRST = True
EPOCHS = 1
DATASET_DIR = None
SPLIT_CSV = None
PRETRAINED_YOLO26M = None
PRETRAINED_YOLO12M = None
IMAGE_DIR = None
# 기존 학습 가중치를 사용할 때만 아래 네 값을 입력하세요.
YOLO_26M_A = None
YOLO_26M_B = None
YOLO_12M = None
CASCADE_WEIGHTS = None
OUTPUT_CSV = 'ensemble_predictions.csv'


def main():
    if IMAGE_DIR is None:
        raise ValueError('main.py 상단의 IMAGE_DIR을 입력하세요.')
    root = Path(__file__).resolve().parent
    paths = sorted(p.resolve() for p in Path(IMAGE_DIR).iterdir()
                   if p.is_file() and p.suffix.lower() in {'.png', '.jpg', '.jpeg'})
    if not paths:
        raise ValueError('이미지 폴더에 PNG 또는 JPG 파일이 없습니다.')
    class_map = json.loads((root / 'models' / 'class_map.json').read_text(encoding='utf-8-sig'))
    class_ids = {int(k): str(v) for k, v in class_map['yolo_to_original'].items()}
    cascade_config = json.loads((root / 'models' / 'cascade_config.json').read_text(encoding='utf-8'))
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    if TRAIN_FIRST:
        if any(value is None for value in (DATASET_DIR, SPLIT_CSV, PRETRAINED_YOLO26M, PRETRAINED_YOLO12M)):
            raise ValueError('데이터셋, 분할표, YOLO 사전학습 가중치 경로를 입력하세요.')
        from models.train import train_all
        weights = train_all(DATASET_DIR, SPLIT_CSV, PRETRAINED_YOLO26M, PRETRAINED_YOLO12M,
                            class_ids, epochs=EPOCHS, device=device)
    else:
        if any(value is None for value in (YOLO_26M_A, YOLO_26M_B, YOLO_12M, CASCADE_WEIGHTS)):
            raise ValueError('기존 학습 가중치 네 개의 경로를 입력하세요.')
        weights = [Path(p).expanduser().resolve() for p in (YOLO_26M_A, YOLO_26M_B, YOLO_12M, CASCADE_WEIGHTS)]
    for path in weights:
        if not path.is_file():
            raise FileNotFoundError(f'가중치 파일 없음: {path}')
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
