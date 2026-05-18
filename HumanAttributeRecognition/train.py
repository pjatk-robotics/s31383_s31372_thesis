import torch
from IPython.core.pylabtools import figsize
from torch.utils.data import DataLoader
from torchvision import transforms
import kagglehub
from dataset_parsing import PADataset
import model_management
from matplotlib import pyplot as plt
import numpy as np
try:
    import torch_xla
    import torch_xla.core.xla_model as xm
    import torch_xla.distributed.xla_multiprocessing as xmp
    import torch_xla.distributed.parallel_loader as pl
except ModuleNotFoundError as e:
    pass

DATASET_NAME = "yuulind/pa-100k"
IMGS_DIR = "data"
TRAIN_LABELS_FILENAME = "train.csv"
VAL_LABELS_FILENAME = "val.csv"
TEST_LABELS_FILENAME = "test.csv"


def install_dataset(output_path='dataset', img_size=(288, 144)) -> tuple[PADataset, PADataset]:
    global DATASET_NAME, IMGS_DIR, TRAIN_LABELS_FILENAME, VAL_LABELS_FILENAME

    path = kagglehub.dataset_download(DATASET_NAME, output_dir=output_path)
    print("Path to dataset files:", path)

    output_path += "/PA-100K/"
    imgs_dir_path = output_path + IMGS_DIR

    train_transforms = transforms.Compose([
        transforms.Resize(img_size),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    val_transforms = transforms.Compose([
        transforms.Resize(img_size),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    dataset_train = PADataset(output_path + TRAIN_LABELS_FILENAME, imgs_dir_path, transform=train_transforms)
    dataset_val = PADataset(output_path + VAL_LABELS_FILENAME, imgs_dir_path, transform=val_transforms)
    dataset_test = PADataset(output_path + TEST_LABELS_FILENAME, imgs_dir_path, transform=val_transforms)
    return dataset_train, dataset_val, dataset_test


def train(batch_size=128, num_epochs=100, num_workers=0, use_tpu=False) -> list:
    dataset_train, dataset_val, dataset_test = install_dataset()
    train_loader = DataLoader(
        dataset_train,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_tpu
    )
    val_loader = DataLoader(
        dataset_val,
        batch_size=batch_size*2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_tpu
    )
    test_loader = DataLoader(
        dataset_test,
        batch_size=batch_size*2,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_tpu
    )

    device = model_management.get_device()
    model = model_management.HAR_Network(len(dataset_train.attributes), device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=5, factor=0.2)
    early_stopping = model_management.EarlyStopper(patience=5, min_delta=0.001)

    losses, general_accuracies, val_losses, val_general_accuracies  = [], [], [], []
    for epoch in range(num_epochs):
        total, correct = 0, 0
        epoch_loss = 0

        if use_tpu:
            loader = pl.ParallelLoader(train_loader, [device]).per_device_loader(device)
        else:
            loader = train_loader

        loss_t, acc_t = model.deploy(loader, train=True, optimizer=optimizer)

        lr = optimizer.param_groups[0]['lr']
        losses.append(loss_t)
        general_accuracies.append(acc_t)
        print(f'Epoch: {epoch + 1}: train loss {loss_t:.4f}, train acc: {acc_t:.4f}, lr: {lr:.6f}')

        if use_tpu:
            loader = pl.ParallelLoader(val_loader, [device]).per_device_loader(device)
        else:
            loader = val_loader

        loss_v, acc_v = model.deploy(loader, train=False)
        val_losses.append(loss_v)
        val_general_accuracies.append(acc_v)
        lr_scheduler.step(metrics=loss_v)

        print(f'\tval loss {loss_v:.4f}, val acc: {acc_v:.4f}')
        if early_stopping.call(loss_v, model):
            break

    final_test_loss, final_test_acc = model.deploy(test_loader)
    print(f'Test loss: {np.mean(final_test_loss):.4f}'
          f'Test general accuracy: {final_test_acc:.4f}')

    return model, losses, general_accuracies, val_losses, val_general_accuracies

def eval_training(losses, general_accuracies, val_losses, val_general_accuracies):
    plt.figure(figsize=(16, 6))

    plt.subplot(121)
    plt.plot(losses, label='train')
    plt.plot(val_losses, label='val')
    plt.xlabel('epoch')
    plt.ylabel('loss')
    plt.title('Losses VS Epochs')
    plt.legend()

    plt.subplot(122)
    plt.plot(general_accuracies, label='train')
    plt.plot(val_general_accuracies, label='val')
    plt.xlabel('epoch')
    plt.ylabel('acc')
    plt.title('General Accuracies VS Epochs')
    plt.legend()

if __name__ == '__main__':
    model, losses, general_accuracies, val_losses, val_general_accuracies = train()
    eval_training(losses, general_accuracies, val_losses, val_general_accuracies)
