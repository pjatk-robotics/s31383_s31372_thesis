import torch
import pytorch_lightning as pl
from datapreprocessor.models.preprocessor import ImagePreprocessor
from datapreprocessor.models.yolo_segmenter import YOLOv8SoftSegmenter
from datapreprocessor.metrics import soft_iou_loss


class TrainingModule(pl.LightningModule):

    def __init__(self, yolo_weights, learning_rate, person_class_id, num_classes=80, mask_dim=32, max_candidates=30):
        super().__init__()
        self.preprocessor = ImagePreprocessor(pretrained=True)
        self.segmenter = YOLOv8SoftSegmenter(
            yolo_weights,
            person_class_id,
            num_classes,
            mask_dim,
            max_candidates,
        )
        self.learning_rate = learning_rate


    def training_step(self, batch, batch_idx):
        images, masks = batch
        prediction = self.segmenter(self.preprocessor(images))
        loss = soft_iou_loss(prediction, masks)
        self.log("train_loss", loss, prog_bar=True)
        return loss


    def validation_step(self, batch, batch_idx):
        images, masks = batch
        baseline = self.segmenter(images)
        prediction = self.segmenter(self.preprocessor(images))
        baseline_loss = soft_iou_loss(baseline, masks)
        loss = soft_iou_loss(prediction, masks)
        self.log("val_loss", loss, prog_bar=True)
        self.log("baseline_val_loss", baseline_loss, prog_bar=True)
        return loss


    def configure_optimizers(self):
        return torch.optim.Adam(self.preprocessor.parameters(), lr=self.learning_rate)
