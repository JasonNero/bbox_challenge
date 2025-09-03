from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from torch.utils.data import Dataset


class SereactDataset(Dataset):
    """Pose estimation dataset using regular 8bit images."""

    MEAN = (0.485, 0.456, 0.406)  # TODO
    STD = (0.229, 0.224, 0.225)  # TODO

    def __init__(self, data_dir, parser_kwargs=None, transform=None):
        super(SereactDataset, self).__init__()
        parser_kwargs = parser_kwargs or {}
        self.data_dir = data_dir
        self._transform = transform

    def __getitem__(self, index):
        """
        Args:
            index (int): Index
        Returns:
            tuple: Tuple (8bit image, annotations (target)).
        """
        img_info = self._parser.img_infos[index]
        target = {
            "img_idx": index,
            "img_size": (img_info["width"], img_info["height"]),
            "K": img_info["K"],
        }
        if self._parser.has_labels:
            ann = self._parser.get_ann_info(index)
            target.update(ann)

        img_path = self.data_dir / img_info["file_name"]
        img = cv2.imread(img_path.as_posix(), cv2.IMREAD_COLOR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        if self.transform is not None:
            img, target = self.transform(img, target)

        return img, target

    def __len__(self):
        return len(self._parser.img_ids)

    @property
    def parser(self):
        return self._parser

    @property
    def transform(self):
        return self._transform

    @transform.setter
    def transform(self, t):
        self._transform = t
