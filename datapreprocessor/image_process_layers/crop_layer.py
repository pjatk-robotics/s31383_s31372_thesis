import torch
from torch import Tensor
from torch.nn import Module
from ultralytics import YOLO


class SmartCrop(Module):
    def __init__(self):
        super().__init__()
        yolo_wrapper = YOLO('yolo26m.pt')
        self.yolo = yolo_wrapper.model
        self.yolo.requires_grad = False

    def forward(self, modified: Tensor) -> tuple[Tensor,Tensor]:
        yolo_output = self.yolo(modified)[0]

        classes2scores = yolo_output[..., 4:]

        #not finished yet
        boxes = yolo_output[...,:4].int()

        mask = torch.zeros((modified.shape[0],*modified.shape[2:]),dtype=torch.bool)
        mask[:,boxes[...,0]:boxes[...,2], boxes[...,1]:boxes[...,3]] = True

        noise_mask = yolo_output[...,-2] > 0.8

        return classes2scores, noise_mask & mask