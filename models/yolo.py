"""YOLO 추론 결과를 원본 약 번호와 픽셀 좌표로 변환한다."""
from ultralytics import YOLO


def predict(paths, weights, image_size, batch, device, class_ids):
    model = YOLO(str(weights))
    pairs = enumerate(model.names) if isinstance(model.names, list) else model.names.items()
    if {int(k): str(v) for k, v in pairs} != class_ids:
        raise ValueError(f'YOLO 가중치의 클래스 연결표가 다릅니다: {weights}')
    predictions = {}
    for result in model.predict(source=[str(p) for p in paths], imgsz=image_size,
                                batch=batch, device=device, conf=0.001,
                                max_det=100, stream=True, verbose=False):
        boxes = result.boxes.cpu()
        predictions[str(result.path)] = [
            {'category_id': int(class_ids[int(cls)]), 'score': float(score),
             'xyxy': [float(x) for x in box]}
            for cls, score, box in zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist())
        ]
    return predictions
