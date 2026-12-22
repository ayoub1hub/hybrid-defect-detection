"""Inference for a trusted Swin-T multi-label checkpoint from the DL benchmark."""
from pathlib import Path


def load_swin_checkpoint(path):
    import torch
    from torchvision import transforms
    from models.dl.classifiers import build_classifier

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    saved = torch.load(Path(path), map_location="cpu", weights_only=True)
    if saved.get("model") != "swin_t":
        raise ValueError("Expected a swin_t checkpoint")
    classes = list(saved["classes"])
    thresholds = [float(t) for t in saved["thresholds"]]
    size = int(saved["size"])
    if not classes or len(classes) != len(thresholds) or size < 1:
        raise ValueError("Invalid checkpoint metadata")
    if any(not 0 <= t <= 1 for t in thresholds):
        raise ValueError("Invalid classification thresholds")
    model = build_classifier("swin_t", len(classes), pretrained=False)
    model.load_state_dict(saved["state_dict"])
    model.to(device).eval()
    transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return model, transform, device, classes, thresholds


def classify_image(image, bundle):
    import torch

    model, transform, device, classes, thresholds = bundle
    tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.inference_mode():
        scores = model(tensor).sigmoid()[0].cpu().tolist()
    return [
        {"Classe": name, "Score": score, "Seuil": threshold, "Présent": score >= threshold}
        for name, score, threshold in zip(classes, scores, thresholds)
    ]

