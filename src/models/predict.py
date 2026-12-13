from pathlib import Path

import torch
from PIL import Image, ImageOps

from .cnn import build_model
from .dataset import transform


def predict(checkpoint, image):
    state = torch.load(checkpoint,map_location='cpu',weights_only=True)
    model = build_model(state['backbone'],pretrained=False)
    model.load_state_dict(state['state_dict'])
    model.eval()
    target = Path(image)
    paths = sorted(p for p in target.iterdir() if p.suffix.lower() in {'.jpg','.jpeg','.png'}) if target.is_dir() else [target]
    result = []
    with torch.no_grad():
        for path in paths:
            with Image.open(path) as img:
                tensor = transform(img_size=int(state.get('img_size', 224)))(ImageOps.exif_transpose(img).convert('RGB')).unsqueeze(0)
            prob = float(torch.sigmoid(model(tensor)).item())
            result.append(dict(image=str(path),probability=prob,label='congested' if prob>=.5 else 'non_congested'))
    return result
