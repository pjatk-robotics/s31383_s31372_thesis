def soft_iou_loss(prediction, target, epsilon=1e-6):
    prediction = prediction.clamp(0, 1)
    target = target.float()
    intersection = (prediction * target).sum(dim=(1, 2, 3))
    union = (prediction + target - prediction * target).sum(dim=(1, 2, 3))
    return (1.0 - (intersection + epsilon) / (union + epsilon)).mean()


def binary_iou(prediction, target, threshold=0.5, epsilon=1e-6):
    prediction = prediction >= threshold
    target = target >= 0.5
    intersection = (prediction & target).sum(dim=(1, 2, 3)).float()
    union = (prediction | target).sum(dim=(1, 2, 3)).float()
    return ((intersection + epsilon) / (union + epsilon)).mean()
