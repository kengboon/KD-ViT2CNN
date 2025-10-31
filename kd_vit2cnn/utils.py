from pathlib import Path
import random

def get_image_files(root_dir, extensions=(".jpg", ".jpeg", ".bmp", ".png", ".gif", ".tiff")):
    root = Path(root_dir)
    image_files = [str(p) for p in root.rglob("*") if p.suffix.lower() in extensions]
    return image_files

def random_split(data, ratio=0.8, seed=None):
    if seed is not None:
        random.seed(seed)
    n = int(len(data) * ratio)
    shuffled = data.copy()
    random.shuffle(shuffled)
    return shuffled[:n], shuffled[n:]