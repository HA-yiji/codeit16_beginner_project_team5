"""팀 Cascade R-CNN 코드를 이용한 이미지 폴더 추론."""
import torch
from PIL import Image
from torchvision.transforms.functional import to_tensor
from .cascade_rcnn import build_cascade_rcnn


def predict(paths, weights, class_ids, config, device):
    model = build_cascade_rcnn(
        len(class_ids), pretrained=False,
        trainable_backbone_layers=int(config.get('trainable_backbone_layers', 3)),
        conf_threshold=float(config.get('conf_threshold', 0.001)),
        nms_threshold=float(config.get('nms_threshold', 0.5)),
        max_detections=int(config.get('max_detections', 100)),
        cascade_args=config.get('cascade_config'),
    )
    model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
    model.to(device).eval()
    results = {}
    with torch.inference_mode():
        for path in paths:
            with Image.open(path) as image:
                tensor = to_tensor(image.convert('RGB')).to(device)
            with torch.amp.autocast('cuda', enabled=device.startswith('cuda') and config.get('amp', True)):
                result = model([tensor])[0]
            items = []
            for label, score, box in zip(result['labels'].cpu().tolist(), result['scores'].float().cpu().tolist(), result['boxes'].float().cpu().tolist()):
                if score >= 0.05 and label >= 1:
                    items.append({'category_id': int(class_ids[label - 1]), 'score': score, 'xyxy': box})
            results[str(path)] = items
    return results
