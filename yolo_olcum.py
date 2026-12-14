"""COCO8-seg poligonlarıyla kutu ve maske eşleştirme."""
import cv2
import numpy as np
import torch
from torchvision.ops import box_iou


def polygon_mask(points, shape):
    """Piksel koordinatlarındaki poligonu (yükseklik, genişlik) boyutunda doldur."""
    h, w = shape
    pixels = np.clip(np.rint(points), 0, [w - 1, h - 1]).astype(np.int32)
    mask = np.zeros(shape, np.uint8)
    cv2.fillPoly(mask, [pixels], 1)
    return mask.astype(bool)


def match_count(result, references):
    """Güven sırasıyla aynı sınıftaki en iyi boş referansı eşleştir (IoU ≥ 0,50)."""
    if not references or not len(result['scores']):
        return 0
    classes = np.array([c for c, _ in references])
    masks = result['masks']
    if masks is None:
        boxes = np.array([np.r_[p.min(axis=0), p.max(axis=0)] for _, p in references])
        ious = box_iou(torch.as_tensor(result['boxes']), torch.as_tensor(boxes)).numpy()
    else:
        ious = np.zeros((len(masks), len(references)))
        for j, (c, points) in enumerate(references):
            target = polygon_mask(points, masks.shape[1:])
            for i in np.flatnonzero(result['classes'] == c):
                intersection = np.count_nonzero(masks[i] & target)
                union = np.count_nonzero(masks[i] | target)
                ious[i, j] = intersection / union if union else 0.

    matched = np.zeros(len(references), dtype=bool)
    for i in np.argsort(-result['scores'], kind='stable'):
        valid = ~matched & (classes == result['classes'][i]) & (ious[i] >= .5)
        if valid.any():
            matched[np.argmax(np.where(valid, ious[i], -1))] = True
    return int(matched.sum())
