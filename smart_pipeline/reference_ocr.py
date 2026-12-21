"""Offline CRAFT word quadrilaterals and PARSeq base recognition."""
import inspect
from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image
import torch
from torchvision.transforms import functional as F


class CraftParseq:
    def __init__(self, assets: Path):
        from easyocr.craft import CRAFT
        from easyocr.detection import copyStateDict
        repo = assets / "parseq"
        if not (repo / "strhub").is_dir():
            raise FileNotFoundError("Set up the reference OCR models using setup_ocr.ps1")
        sys.path.insert(0, str(repo))
        from strhub.data.utils import Tokenizer
        from strhub.models.parseq.model import PARSeq
        from strhub.models.utils import _get_config
        cfg = _get_config("parseq")
        self.tokenizer = Tokenizer(cfg["charset_train"])
        cfg["num_tokens"] = len(self.tokenizer)
        self.recognizer = PARSeq(**{k:cfg[k] for k in inspect.signature(PARSeq).parameters}).eval()
        self.recognizer.load_state_dict(torch.load(assets/"parseq-bb5792a6.pt", map_location="cpu", weights_only=True))
        self.detector = CRAFT().eval()
        state = torch.load(assets/"craft/craft_mlt_25k.pth", map_location="cpu", weights_only=True)
        self.detector.load_state_dict(copyStateDict(state))

    @torch.inference_mode()
    def __call__(self, gray):
        from easyocr.detection import test_net
        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        padded = cv2.copyMakeBorder(rgb,32,32,32,32,cv2.BORDER_CONSTANT,value=(255,)*3)
        # Upsample smaller pages for short subscripts. On large scans the
        # ordinary CRAFT thresholds suppress more symbol-as-word proposals.
        scale, strong, link, weak = (1.5,.55,.25,.30) if max(gray.shape)<1500 else (1.,.7,.4,.4)
        boxes, _ = test_net(2560, scale, self.detector, padded, strong, link, weak, False, "cpu")
        records = []
        for quad in boxes[0]:
            # CRAFT gives a cyclic quadrilateral anchored at its top-left corner.
            q = np.clip(np.float32(quad)-32, [0,0], [gray.shape[1]-1,gray.shape[0]-1]).astype(np.float32)
            width = max(2,round(max(np.linalg.norm(q[1]-q[0]),np.linalg.norm(q[2]-q[3]))))
            height = max(2,round(max(np.linalg.norm(q[3]-q[0]),np.linalg.norm(q[2]-q[1]))))
            dst = np.float32([[0,0],[width-1,0],[width-1,height-1],[0,height-1]])
            crop = cv2.warpPerspective(rgb, cv2.getPerspectiveTransform(q,dst), (width,height), borderValue=(255,)*3)
            crops = [crop] if height <= 1.5*width else [np.rot90(crop),np.rot90(crop,3)]
            tensors = [F.normalize(F.to_tensor(Image.fromarray(c).resize((128,32),Image.Resampling.BICUBIC)),
                                   [.5]*3,[.5]*3) for c in crops]
            logits = self.recognizer(self.tokenizer, torch.stack(tensors))
            labels, probs = self.tokenizer.decode(logits.softmax(-1))
            options = [(float(p.mean()), label) for p, label in zip(probs,labels) if label]
            if options:
                score, value = max(options)
                records.append(dict(text=value, confidence=score, uncertain=score<.85, polygon=q.tolist()))
        return records

