import random

from torch.utils.data import Dataset

class CustomDataLoader:
    def __init__(
            self,
            dataset: Dataset,
            processor=None,
            transforms=None,
            transforms_v1=False,
            batch_size: int=1,
            shuffle: bool=False,
            drop_last: bool=False,
            ):
        self.dataset = dataset
        self.processor = processor
        self.transforms = transforms
        self.transforms_v1 = transforms_v1
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.indices = list(range(len(dataset)))

    def __iter__(self):
        if self.shuffle:
            random.shuffle(self.indices)

        for start in range(0, len(self.indices), self.batch_size):
            batch_indices = self.indices[start: start + self.batch_size]
            if self.drop_last and len(batch_indices) < self.batch_size:
                continue

            batch = [self.dataset[i] for i in batch_indices]
            processed_batch = self.processor(images=batch, return_tensors="pt") \
                if (self.processor is not None) else None
            transformed_batch = \
                ([self.transforms(i) for i in batch] if self.transforms_v1 else self.transforms(batch))\
                if (self.transforms is not None) else None
            yield processed_batch, transformed_batch

    def __len__(self):
        if self.drop_last:
            return len(self.indices) // self.batch_size
        else:
            return (len(self.indices) + self.batch_size - 1) // self.batch_size
