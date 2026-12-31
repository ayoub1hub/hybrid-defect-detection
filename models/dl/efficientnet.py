"""EfficientNet-B0 multi-label classifier."""
from .classifiers import build_classifier


def make_model(num_classes, pretrained=True):
    return build_classifier("efficientnet_b0", num_classes, pretrained)

