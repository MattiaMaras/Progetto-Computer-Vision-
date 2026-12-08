import torch
import torchvision
from PIL import Image
from torchvision.transforms.functional import to_tensor
from tqdm import tqdm

from config import CFG, OUTPUT_DIR

COCO_PERSON = 1
CACHE_DIR = OUTPUT_DIR / "cache"


def build_detector():
    weights = torchvision.models.detection.FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1
    model = torchvision.models.detection.fasterrcnn_resnet50_fpn_v2(
        weights=weights, box_score_thresh=CFG["det_cache_min_score"])
    return model.eval()


@torch.no_grad()
def detect_persons(model, img_dir, image_names, device):
    model.to(device)
    out = {}
    for name in tqdm(image_names, desc="detector"):
        img = to_tensor(Image.open(img_dir / name).convert("RGB")).to(device)
        det = model([img])[0]
        person = det["labels"] == COCO_PERSON
        out[name] = (det["boxes"][person].cpu(), det["scores"][person].cpu())
    return out


def cached_detections(split_name, img_dir, image_names, device):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"detections_{split_name}.pt"
    if path.exists():
        dets = torch.load(path)
        if set(image_names) <= set(dets):
            return dets
    dets = detect_persons(build_detector(), img_dir, image_names, device)
    torch.save(dets, path)
    return dets
