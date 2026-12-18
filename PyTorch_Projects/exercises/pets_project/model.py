# Model for the Pets project.
import torch.nn as nn
from torchvision import models

# Write build_model(num_classes, pretrained=True): a resnet18 (ImageNet weights if pretrained, else weights=None)
# with its fc layer replaced by a Linear to num_classes.

# Write set_backbone_trainable(model, trainable): requires_grad = trainable for every parameter
# except the fc layer, which always stays trainable.
