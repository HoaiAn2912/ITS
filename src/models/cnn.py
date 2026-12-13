from torch import nn
from torchvision import models


def build_model(backbone='mobilenet_v3_small', pretrained=True, freeze_backbone=False):
    if backbone == 'mobilenet_v3_small':
        model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT if pretrained else None)
        if freeze_backbone:
            for p in model.features.parameters(): p.requires_grad = False
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features,1)
    elif backbone == 'resnet18':
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        if freeze_backbone:
            for p in model.parameters(): p.requires_grad = False
        model.fc = nn.Linear(model.fc.in_features,1)
    elif backbone == 'efficientnet_b0':
        model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT if pretrained else None)
        if freeze_backbone:
            for p in model.features.parameters(): p.requires_grad = False
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features,1)
    elif backbone == 'convnext_tiny':
        model = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None)
        if freeze_backbone:
            for p in model.features.parameters(): p.requires_grad = False
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, 1)
    else:
        raise ValueError('unsupported backbone')
    return model
