import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models
import copy
from tqdm import tqdm
try:
    import torch_xla.core.xla_model as xm
except ModuleNotFoundError:
    pass

class HAR_Network(nn.Module):
    def __init__(self, num_attributes : int, device='cpu', use_tpu = False):
        super().__init__()
        self.backbone = models.resnet50(weights='DEFAULT')
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(num_features, num_attributes)
        self.loss_fn = nn.BCEWithLogitsLoss()

        self.device = device
        self.use_tpu = use_tpu

    def forward(self, x):
        return self.backbone(x)

    def deploy(self, loader : DataLoader, train=False, optimizer=None):
        total, correct = 0, 0
        epoch_loss = 0

        if train:
            self.train()
        else:
            self.eval()
        for X, y in tqdm(loader, desc=f"Processing..."):
            if not self.use_tpu:
                X, y = X.to(self.device), y.to(self.device)
            if optimizer:
                optimizer.zero_grad()
            with torch.set_grad_enabled(train):
                logits = self(X)
                loss = self.loss_fn(logits, y)

            if train:
                loss.backward()
                if self.use_tpu:
                    xm.optimizer_step(optimizer=optimizer)
                else:
                    optimizer.step()

            with torch.no_grad():
                predicted_labels = (torch.sigmoid(logits) > 0.5).float()
                total += y.numel()
                correct += (predicted_labels == y).sum()
                epoch_loss += loss

        acc = correct.item() / total
        final_loss = epoch_loss.item() / len(loader)
        return final_loss, acc

    def predict(self, img):
        self.eval()
        with torch.no_grad():
            if not self.use_tpu:
                img = img.to(self.device)
            logits = self(img)
            pred_labels = (torch.sigmoid(logits) > 0.5).int()
            return pred_labels.cpu().numpy()[0]

class EarlyStopper:
    def __init__(self, patience=5, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float('inf')
        self.best_state = None
        self.counter = 0

    def call(self, loss : float, model : nn.Module) -> bool:
        if loss < self.best_loss - self.min_delta:
            self.best_loss = loss
            self.best_state = copy.deepcopy(model.state_dict())
            self.counter = 0
        else:
            self.counter += 1
            if self.counter > self.patience and self.best_state:
                model.load_state_dict(self.best_state)
                print(f'Returned to the best weights with loss: {self.best_loss}')
                return True
        return False

def get_device(use_tpu=False):
    if use_tpu:
        device = xm.xla_device()
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    print(f"Using device: {device}")
    return device