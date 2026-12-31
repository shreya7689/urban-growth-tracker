"""Grad-CAM: show which part of a tile led to its label."""
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.predict import CLASS_TO_GROUP, TILE


def explain(model, tile, group=None):
    """Explain one 64 x 64 tile.

    group: explain this group instead of the model's own choice.
    Returns the predicted class, its probability, and a heatmap from 0 to 1.
    """
    kept = {}

    def keep(module, inputs, output):
        output.retain_grad()
        kept["maps"] = output

    hook = model.net.layer4.register_forward_hook(keep)     # the last convolution block
    try:
        with torch.enable_grad():
            x = model.prepare(np.array(tile.convert("RGBA"))[None]).requires_grad_()
            logits = model.net(x)[0]
            target = int(logits.argmax())
            if group:
                members = [i for i, name in enumerate(model.classes) if CLASS_TO_GROUP[name] == group]
                target = max(members, key=lambda i: logits[i].item())
            model.net.zero_grad()
            logits[target].backward()
    finally:
        hook.remove()

    maps, gradients = kept["maps"].detach()[0].cpu(), kept["maps"].grad[0].cpu()
    weights = gradients.mean((1, 2))                         # how much each feature map matters
    heat = F.relu((weights[:, None, None] * maps).sum(0))    # keep only support for the class
    heat = F.interpolate(heat[None, None], size=(TILE, TILE), mode="bicubic", align_corners=False)[0, 0]
    heat = heat.clamp(min=0)
    if heat.max() > 0:
        heat = heat / heat.max()
    model.net.zero_grad()
    return model.classes[target], float(logits.detach().softmax(0)[target]), heat.numpy()


def overlay(tile, heat, scale=5):
    """Draw the heatmap over an enlarged tile: clear = ignored, yellow to red = important."""
    size = (TILE * scale, TILE * scale)
    base = np.array(tile.convert("RGB").resize(size, Image.BICUBIC)).astype(float)
    h = np.array(Image.fromarray((heat * 255).astype("uint8")).resize(size, Image.BICUBIC)) / 255.0
    color = np.stack([np.full_like(h, 255), 230 * (1 - h), np.zeros_like(h)], -1)
    alpha = (0.65 * h)[..., None]
    return Image.fromarray((base * (1 - alpha) + color * alpha).astype("uint8"))
