import csv
import random
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms

from ..config import ROOT

MEAN = (0.485,0.456,0.406)
STD = (0.229,0.224,0.225)


def transform(train=False, img_size=224):
    if not isinstance(img_size, int) or not 64 <= img_size <= 1024:
        raise ValueError('img_size must be an integer within [64, 1024]')
    items = [transforms.Lambda(lambda img: ImageOps.pad(img,(img_size,img_size),color=(0,0,0)))]
    if train:
        items += [transforms.RandomHorizontalFlip(),transforms.ColorJitter(brightness=.1,contrast=.1)]
    return transforms.Compose(items+[transforms.ToTensor(),transforms.Normalize(MEAN,STD)])


class ManifestDataset(Dataset):
    def __init__(self, path, train=False, max_samples=None, seed=42, img_size=224):
        with Path(path).open(encoding='utf-8',newline='') as f:
            self.rows = list(csv.DictReader(f))
        if max_samples:
            buckets = defaultdict(list)
            for row in self.rows:
                buckets[(row['lighting_condition'],row['congestion_binary'])].append(row)
            rng = random.Random(seed)
            for bucket in buckets.values():
                rng.shuffle(bucket)
            selected = []
            while len(selected) < max_samples and any(buckets.values()):
                for key in sorted(buckets):
                    if buckets[key] and len(selected) < max_samples:
                        selected.append(buckets[key].pop())
            self.rows = selected
        self.transform = transform(train, img_size)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self,index):
        row = self.rows[index]
        path = (ROOT / row['file_path']).resolve()
        if not path.is_relative_to(ROOT.resolve()):
            raise ValueError('manifest image path escapes project root')
        with Image.open(path) as img:
            image = ImageOps.exif_transpose(img).convert('RGB')
            tensor = self.transform(image)
        return tensor,int(row['congestion_binary'])
