"""Swin-T multi-label classifier."""
from .classifiers import build_classifier


def make_model(num_classes, pretrained=True):
    return build_classifier("swin_t", num_classes, pretrained)

