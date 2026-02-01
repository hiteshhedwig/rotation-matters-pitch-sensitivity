"""Adapter for the official xinzhuma/monodle evaluation code and released weights."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import cv2
import numpy as np
from PIL import Image
import torch


class MonoDLE:
    def __init__(self, archive, checkpoint):
        # Import the upstream modules directly. The GitHub archive contains
        # namespace packages so zipimport alone is insufficient.
        with TemporaryDirectory() as folder, ZipFile(archive) as source:
            entry = next(name for name in source.namelist() if name.endswith("/lib/models/centernet3d.py"))
            root = entry.split("/lib/models/")[0]
            for name in source.namelist():
                if name.startswith(root + "/lib/") and name.endswith(".py"):
                    source.extract(name, folder)
            sys.path.insert(0, str(Path(folder) / root))
            try:
                from lib.models.centernet3d import CenterNet3D
                from lib.backbones import dla
                from lib.helpers.decode_helper import extract_dets_from_outputs, decode_detections
                from lib.datasets.kitti.kitti_utils import get_affine_transform, Calibration
            finally:
                sys.path.pop(0)
        self.extract = extract_dets_from_outputs
        self.decode = decode_detections
        self.transform = get_affine_transform
        self.calibration = Calibration
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.set_num_threads(min(6, torch.get_num_threads()))
        cv2.setNumThreads(1)
        # The checkpoint contains the entire DLA backbone.
        with patch.object(dla.DLA, "load_pretrained_model", return_value=None):
            model = CenterNet3D(backbone="dla34", neck="DLAUp", num_class=3)
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        weights = saved.get("model_state", saved)
        if all(k.startswith("module.") for k in weights):
            weights = {key[7:]: value for key, value in weights.items()}
        model.load_state_dict(weights, strict=True)
        self.model = model.to(self.device).eval()

    @torch.inference_mode()
    def __call__(self, bgr, projection):
        """Return decoded Cars before the official two-decimal KITTI export."""
        image = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        size = np.array(image.size)
        network = np.array([1280, 384])
        _, inverse = self.transform(size / 2, size, 0, network, inv=1)
        image = image.transform(tuple(network), Image.Transform.AFFINE, tuple(inverse.ravel()),
                                resample=Image.Resampling.BILINEAR)
        pixels = np.asarray(image, dtype=np.float32) / 255
        pixels -= np.array([.485, .456, .406], dtype=np.float32)
        pixels /= np.array([.229, .224, .225], dtype=np.float32)
        tensor = torch.from_numpy(pixels.transpose(2, 0, 1).copy()).unsqueeze(0)
        outputs = self.model(tensor.to(self.device))
        detections = self.extract(outputs, K=50).cpu().numpy()
        # Decoding uses only P2. The two identity transforms are unused.
        calib = self.calibration({"P2": projection.astype(np.float32), "R0": np.eye(3), "Tr_velo2cam": np.eye(3, 4)})
        info = {"img_id": [0], "bbox_downsample_ratio": [size / (network // 4)]}
        predictions = self.decode(detections, info, [calib], np.zeros((3, 3), np.float32), .2)[0]
        return [[0., 0.] + [float(v) for v in row[1:]] for row in predictions if row[0] == 1]
