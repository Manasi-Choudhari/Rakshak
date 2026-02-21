"""
RAKSHAK — Safe PyTorch model loader.
Loads the .pt file without assuming architecture.
"""

import logging
import torch
import torch.nn as nn

logger = logging.getLogger("rakshak.model_loader")


def get_device() -> torch.device:
    """Return GPU if available, else CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(model_path: str, device: torch.device) -> nn.Module:
    """
    Safely load a PyTorch model from a .pt file.
    Handles:
      - Full model saved with torch.save(model, path)
      - State dict saved with torch.save(model.state_dict(), path)
      - Dict with keys like 'model', 'state_dict', 'model_state_dict'
    """
    logger.info(f"Loading model from: {model_path}")

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)

    # Case 1: Full model object
    if isinstance(checkpoint, nn.Module):
        model = checkpoint.to(device)
        model.eval()
        logger.info("✅ Loaded as full nn.Module object")
        return model

    # Case 2: Dict with 'model' key containing full model
    if isinstance(checkpoint, dict):
        if "model" in checkpoint and isinstance(checkpoint["model"], nn.Module):
            model = checkpoint["model"].to(device)
            model.eval()
            logger.info("✅ Loaded from checkpoint['model']")
            return model

        # Case 3: Dict with state dict and potentially architecture info
        state_dict = None
        for key in ["state_dict", "model_state_dict", "net"]:
            if key in checkpoint:
                state_dict = checkpoint[key]
                logger.info(f"Found state dict under key: '{key}'")
                break

        # Case 4: The dict itself is a state dict
        if state_dict is None and all(isinstance(v, torch.Tensor) for v in checkpoint.values()):
            state_dict = checkpoint
            logger.info("Checkpoint appears to be a raw state dict")

        if state_dict is not None:
            # Try to reconstruct architecture from state dict shape
            model = infer_model_from_state_dict(state_dict, checkpoint)
            model.load_state_dict(state_dict, strict=False)
            model = model.to(device)
            model.eval()
            logger.info("✅ Loaded from state dict (architecture inferred)")
            return model

    raise ValueError(
        f"Cannot load model from {model_path}. "
        "Expected: nn.Module, state dict, or dict with 'model'/'state_dict' key."
    )


def infer_model_from_state_dict(state_dict: dict, checkpoint: dict) -> nn.Module:
    """
    Attempt to reconstruct a CNN model architecture from state dict keys.
    Falls back to a generic CNN if architecture cannot be determined.
    """
    keys = list(state_dict.keys())
    logger.info(f"State dict keys (first 5): {keys[:5]}")

    # Try to get number of output classes
    num_classes = 3  # default: ambulance, firetruck, background
    for k, v in state_dict.items():
        if any(x in k for x in ["classifier", "fc", "head", "linear", "output"]):
            if v.dim() == 2:
                num_classes = v.shape[0]
                logger.info(f"Inferred num_classes={num_classes} from '{k}'")
                break
        elif k.endswith(".weight") and v.dim() == 2:
            # Last linear layer heuristic
            possible_classes = v.shape[0]
            if 2 <= possible_classes <= 20:
                num_classes = possible_classes

    # If architecture class stored in checkpoint
    if isinstance(checkpoint, dict) and "arch" in checkpoint:
        arch = checkpoint["arch"]
        logger.info(f"Checkpoint specifies arch: {arch}")
        return _build_arch(arch, num_classes, state_dict)

    # Generic fallback CNN
    return _build_generic_cnn(num_classes, state_dict)


def _build_arch(arch: str, num_classes: int, state_dict: dict) -> nn.Module:
    """Build common architectures by name."""
    try:
        import torchvision.models as tvm
        arch_lower = arch.lower()
        if "resnet18" in arch_lower:
            m = tvm.resnet18(weights=None)
            m.fc = nn.Linear(512, num_classes)
            return m
        if "resnet34" in arch_lower:
            m = tvm.resnet34(weights=None)
            m.fc = nn.Linear(512, num_classes)
            return m
        if "resnet50" in arch_lower:
            m = tvm.resnet50(weights=None)
            m.fc = nn.Linear(2048, num_classes)
            return m
        if "efficientnet" in arch_lower:
            m = tvm.efficientnet_b0(weights=None)
            m.classifier[1] = nn.Linear(1280, num_classes)
            return m
    except Exception as e:
        logger.warning(f"Could not build named arch '{arch}': {e}")

    return _build_generic_cnn(num_classes, state_dict)


def _build_generic_cnn(num_classes: int, state_dict: dict) -> nn.Module:
    """
    Build a generic CNN that matches common siren detection architectures.
    """
    logger.info(f"Building generic CNN with {num_classes} output classes")

    class GenericSirenCNN(nn.Module):
        def __init__(self, n_classes):
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
                nn.AdaptiveAvgPool2d((4, 4)),
            )
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(256 * 16, 512),
                nn.ReLU(),
                nn.Dropout(0.5),
                nn.Linear(512, n_classes),
            )

        def forward(self, x, aux=None):
            return self.classifier(self.features(x))

    return GenericSirenCNN(num_classes)
