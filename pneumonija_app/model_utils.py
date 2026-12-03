"""Modeli, učitavanje istreniranog modela, predikcija i Grad-CAM.
"""
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class SimpleCNN(nn.Module):
    """Jednostavna konvoluciona mreža: 4 bloka (2 konvolucije + BatchNorm + ReLU + MaxPool)."""

    def __init__(self):
        super().__init__()

        def block(c_in, c_out):
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(),
                nn.Conv2d(c_out, c_out, 3, padding=1), nn.BatchNorm2d(c_out), nn.ReLU(),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), block(128, 256))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, 2))

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def build_model(name):
    if name == 'simple_cnn':
        return SimpleCNN()
    if name == 'resnet50':
        m = torchvision.models.resnet50(weights=None)
        m.fc = nn.Linear(m.fc.in_features, 2)
    elif name == 'densenet121':
        m = torchvision.models.densenet121(weights=None)
        m.classifier = nn.Linear(m.classifier.in_features, 2)
    elif name == 'efficientnet_b0':
        m = torchvision.models.efficientnet_b0(weights=None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, 2)
    else:
        raise ValueError(f'Nepoznat model: {name}')
    return m


GRADCAM_LAYER = {
    'simple_cnn': lambda m: m.features[-1],
    'resnet50': lambda m: m.layer4,
    'densenet121': lambda m: m.features.denseblock4,
    'efficientnet_b0': lambda m: m.features[-1],
}


def model_files_exist(model_dir):
    model_dir = Path(model_dir)
    return (model_dir / 'model.pt').exists() and (model_dir / 'config.json').exists()


def load_model(model_dir):
    """Učitava model.pt i config.json iz foldera model_dir."""
    model_dir = Path(model_dir)
    with open(model_dir / 'config.json', encoding='utf-8') as f:
        cfg = json.load(f)
    model = build_model(cfg['model_name'])
    state = torch.load(model_dir / 'model.pt', map_location='cpu')
    model.load_state_dict(state)
    model.eval()
    return model, cfg


def to_tensor(arr_uint8, mean, std):
    """224×224 uint8 snimak -> normalizovan tenzor 1×3×224×224 (kao u treniranju)."""
    x = torch.from_numpy(arr_uint8).float().div(255.).unsqueeze(0).repeat(3, 1, 1)
    mean = torch.tensor(mean).view(3, 1, 1)
    std = torch.tensor(std).view(3, 1, 1)
    return ((x - mean) / std).unsqueeze(0)


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients = None
        self.handle = target_layer.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        self.activations = output
        if output.requires_grad:
            output.register_hook(lambda g: setattr(self, 'gradients', g))

    def __call__(self, x, class_idx=1):
        self.model.zero_grad(set_to_none=True)
        logits = self.model(x)
        logits[:, class_idx].sum().backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode='bilinear', align_corners=False)[0, 0]
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        prob = torch.softmax(logits, dim=1)[0, class_idx]
        return float(prob.detach()), cam.detach().cpu().numpy()

    def remove(self):
        self.handle.remove()


def predict(model, cfg, arr_uint8):
    """Vraća (verovatnoća pneumonije, Grad-CAM mapa 224×224 sa vrednostima 0–1)."""
    x = to_tensor(arr_uint8, cfg['mean'], cfg['std'])
    cam_tool = GradCAM(model, GRADCAM_LAYER[cfg['model_name']](model))
    try:
        with torch.enable_grad():
            prob, cam = cam_tool(x)
    finally:
        cam_tool.remove()
    return prob, cam


# ---------------------------------------------------------------- Ansambl (deo 15 notebooka)

def ensemble_files_exist(model_dir):
    """Da li postoje ensemble.json i svi modeli koje navodi."""
    model_dir = Path(model_dir)
    cfg_path = model_dir / 'ensemble.json'
    if not cfg_path.exists():
        return False
    with open(cfg_path, encoding='utf-8') as f:
        cfg = json.load(f)
    return all((model_dir / f'{n}.pt').exists() for n in cfg['models'])


def load_ensemble(model_dir):
    """Učitava sve modele ansambla. Vraća (rečnik ime -> model, podešavanja)."""
    model_dir = Path(model_dir)
    with open(model_dir / 'ensemble.json', encoding='utf-8') as f:
        cfg = json.load(f)
    models = {}
    for name in cfg['models']:
        m = build_model(name)
        m.load_state_dict(torch.load(model_dir / f'{name}.pt', map_location='cpu'))
        models[name] = m.eval()
    return models, cfg


def predict_ensemble(models, cfg, arr_uint8):
    """Prosek verovatnoća svih modela + Grad-CAM jednog izabranog modela.

    Vraća (prosečna verovatnoća, Grad-CAM mapa, rečnik ime -> verovatnoća tog modela).
    """
    x = to_tensor(arr_uint8, cfg['mean'], cfg['std'])
    probs = {}
    with torch.no_grad():
        for name, m in models.items():
            probs[name] = float(torch.softmax(m(x), dim=1)[0, 1])
    cam_name = cfg.get('gradcam_model', next(iter(models)))
    _, cam = predict(models[cam_name], {'model_name': cam_name, 'mean': cfg['mean'], 'std': cfg['std']}, arr_uint8)
    return float(np.mean(list(probs.values()))), cam, probs
