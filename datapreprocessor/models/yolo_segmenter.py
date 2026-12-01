import torch
from torch import nn
from torch.nn.functional import interpolate
from ultralytics import YOLO


class YOLOv8SoftSegmenter(nn.Module):
    def __init__(self, weights, person_class_id=0, num_classes=80, mask_dim=32, max_candidates=30):
        super().__init__()
        self.yolo = YOLO(weights).model
        self.person_class_id = person_class_id
        self.num_classes = num_classes
        self.mask_dim = mask_dim
        self.max_candidates = max_candidates
        self.yolo.eval()
        self.yolo.requires_grad_(False)

    def train(self, mode=True):
        super().train(mode)
        self.yolo.eval()
        return self

    def forward(self, images):
        raw = self.yolo(images)
        predictions = raw[0].transpose(1, 2)
        prototypes = raw[1][2]

        boxes = predictions[..., :4]
        scores = predictions[..., 4 + self.person_class_id]
        coefficients = predictions[..., 4 + self.num_classes:]

        candidate_count = min(self.max_candidates, scores.shape[1])
        top_scores, top_indices = scores.topk(candidate_count, dim=1)
        boxes = boxes.gather(1, top_indices.unsqueeze(-1).expand(-1, -1, 4))
        coefficients = coefficients.gather(1, top_indices.unsqueeze(-1).expand(-1, -1, self.mask_dim))

        batch = coefficients.shape[0]
        proto_height, proto_width = prototypes.shape[-2:]
        masks = torch.bmm(coefficients, prototypes.flatten(2))
        masks = masks.view(batch, candidate_count, proto_height, proto_width).sigmoid()

        scale_x = proto_width / images.shape[-1]
        scale_y = proto_height / images.shape[-2]
        center_x, center_y, box_width, box_height = boxes.unbind(-1)

        x1 = ((center_x - box_width / 2) * scale_x).clamp(0, proto_width)
        y1 = ((center_y - box_height / 2) * scale_y).clamp(0, proto_height)
        x2 = ((center_x + box_width / 2) * scale_x).clamp(0, proto_width)
        y2 = ((center_y + box_height / 2) * scale_y).clamp(0, proto_height)

        xs = torch.arange(proto_width, device=images.device).view(1, 1, 1, -1)
        ys = torch.arange(proto_height, device=images.device).view(1, 1, -1, 1)
        crop = (
            (xs >= x1[..., None, None])
            & (xs < x2[..., None, None])
            & (ys >= y1[..., None, None])
            & (ys < y2[..., None, None])
        )

        masks = masks * crop.to(masks.dtype) * top_scores[..., None, None]
        union = 1.0 - torch.prod(1.0 - masks.clamp(0, 1), dim=1, keepdim=True)
        return interpolate(union, size=images.shape[-2:], mode="bilinear", align_corners=False)
