"""네 모델을 차례로 학습하는 연결 확인용 코드."""
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import yaml
from ultralytics import YOLO


def train_all(dataset_dir, split_csv, initial_26m, initial_12m, expected_names,
              epochs=1, device='cpu'):
    dataset = Path(dataset_dir).expanduser().resolve()
    split = Path(split_csv).expanduser().resolve()
    initial = [Path(p).expanduser().resolve() for p in (initial_26m, initial_12m)]
    for path in [dataset / 'data.yaml', dataset / 'class_map.json', split, *initial]:
        if not path.is_file():
            raise FileNotFoundError(f'필요한 파일 없음: {path}')
    mapping = json.loads((dataset / 'class_map.json').read_text(encoding='utf-8-sig'))
    actual_names = {int(k): str(v) for k, v in mapping['yolo_to_original'].items()}
    if actual_names != expected_names:
        raise ValueError('데이터셋과 추론 코드의 클래스 연결표가 다릅니다.')
    yaml_data = yaml.safe_load((dataset / 'data.yaml').read_text(encoding='utf-8-sig'))
    yaml_names = yaml_data.get('names')
    pairs = enumerate(yaml_names) if isinstance(yaml_names, list) else yaml_names.items()
    if {int(k): str(v) for k, v in pairs} != expected_names:
        raise ValueError('data.yaml과 클래스 연결표가 다릅니다.')
    yaml_data['path'] = str(dataset)
    out = Path('runs_pipeline') / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True, exist_ok=False)
    local_yaml = (out / 'data.yaml').resolve()
    local_yaml.write_text(yaml.safe_dump(yaml_data, allow_unicode=True, sort_keys=False), encoding='utf-8')
    yolo_device = 0 if device.startswith('cuda') else 'cpu'
    results = []
    for i, (start, size, batch, flip) in enumerate([
        (initial[0], 1280, 4, 0.5),
        (initial[0], 1280, 4, 0.0),
        (initial[1], 640, 8, 0.5),
    ], 1):
        print(f'YOLO {i}/3: {epochs}에폭 학습', flush=True)
        model = YOLO(str(start))
        model.train(data=str(local_yaml), epochs=epochs, imgsz=size, batch=batch,
                    fliplr=flip, device=yolo_device, workers=0,
                    project=str(out.resolve()), name=f'yolo_{i}', exist_ok=False)
        best = Path(model.trainer.best).resolve()
        if not best.is_file():
            raise FileNotFoundError(f'YOLO 학습 가중치가 저장되지 않았습니다: {best}')
        results.append(best)
    cascade_out = (out / 'cascade').resolve()
    cascade_script = Path(__file__).resolve().parent / 'cascade_rcnn.py'
    print(f'Cascade: {epochs}에폭 학습', flush=True)
    subprocess.run([
        sys.executable, str(cascade_script), '--dataset-dir', str(dataset),
        '--split-csv', str(split), '--epochs', str(epochs), '--train-only',
        '--workers', '0', '--device', device, '--out', str(cascade_out),
    ], check=True)
    matches = list(cascade_out.glob('*/best_cascade_rcnn.pt'))
    if len(matches) != 1:
        raise RuntimeError(f'Cascade 가중치를 하나 찾을 수 없습니다: {matches}')
    results.append(matches[0].resolve())
    print(f'연결 확인용 가중치 저장: {out.resolve()}', flush=True)
    return results
