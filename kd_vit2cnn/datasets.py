import os

import cv2
from torch.utils.data import Dataset

class SimpleImageDataset(Dataset):
    def __init__(self, img_dir=None, images=[]):
        self.img_dir = img_dir
        self.images = images
        if self.img_dir is not None:
            for f in os.listdir(self.img_dir):
                if f.lower().endswith((".bmp", ".jpg", ".jpeg")):
                    self.images.append(os.path.join(self.img_dir, f))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        image = self.images[index]
        image = cv2.imread(image)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return image