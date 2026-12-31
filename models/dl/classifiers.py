"""Torchvision backbones with one logit per wood-defect label."""
def build_classifier(name, num_classes, pretrained=True):
    from torch import nn
    from torchvision import models

    if name == "resnet50_coco":
        # COCO detection weights contain a ResNet-50 backbone. Transfer only
        # that backbone to a whole-image, multi-label classification head.
        model = models.resnet50(weights=None)
        if pretrained:
            from torchvision.models.detection import RetinaNet_ResNet50_FPN_Weights

            weights = RetinaNet_ResNet50_FPN_Weights.COCO_V1
            state = weights.get_state_dict(progress=True, check_hash=True)
            prefix = "backbone.body."
            backbone = {key[len(prefix):]: value for key, value in state.items()
                        if key.startswith(prefix)}
            if not backbone:
                raise RuntimeError("COCO weights do not contain the expected ResNet backbone")
            model.fc = nn.Identity()
            missing, unexpected = model.load_state_dict(backbone, strict=False)
            if unexpected or any(not key.endswith("num_batches_tracked") for key in missing):
                raise RuntimeError(f"Incompatible COCO backbone: {missing=}, {unexpected=}")
        model.fc = nn.Linear(2048, num_classes)
        return model

    options = {
        "resnet18": (models.resnet18, models.ResNet18_Weights.DEFAULT),
        "resnet34": (models.resnet34, models.ResNet34_Weights.DEFAULT),
        "resnet50": (models.resnet50, models.ResNet50_Weights.DEFAULT),
        "resnet101": (models.resnet101, models.ResNet101_Weights.DEFAULT),
        "resnet152": (models.resnet152, models.ResNet152_Weights.DEFAULT),
        "efficientnet_b0": (models.efficientnet_b0, models.EfficientNet_B0_Weights.DEFAULT),
        "swin_t": (models.swin_t, models.Swin_T_Weights.DEFAULT),
    }
    if name not in options:
        raise ValueError(f"Unknown backbone: {name}")
    factory, weights = options[name]
    model = factory(weights=weights if pretrained else None)
    if name.startswith("resnet"):
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif name == "swin_t":
        model.head = nn.Linear(model.head.in_features, num_classes)
    else:
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, num_classes)
    return model



