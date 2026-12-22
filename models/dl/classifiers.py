"""Torchvision backbones with one logit per wood-defect label."""
def build_classifier(name, num_classes, pretrained=True):
    from torch import nn
    from torchvision import models

    options = {
        "resnet50": (models.resnet50, models.ResNet50_Weights.DEFAULT),
        "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.DEFAULT),
        "swin_t": (models.swin_t, models.Swin_T_Weights.DEFAULT),
    }
    if name not in options:
        raise ValueError(f"Unknown backbone: {name}")
    factory, weights = options[name]
    model = factory(weights=weights if pretrained else None)
    if name == "resnet50":
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif name == "swin_t":
        model.head = nn.Linear(model.head.in_features, num_classes)
    else:
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    return model



