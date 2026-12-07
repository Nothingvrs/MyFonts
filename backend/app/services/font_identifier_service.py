"""CNN-based font identification service using EfficientNet-B0."""

from typing import List, Tuple

import torch
from PIL import Image

from .font_identifier.inference import load_model, predict


class FontIdentifierService:
    """Wraps the EfficientNet-B0 font classifier for use in the API."""

    def __init__(self):
        self.model = None
        self.classes = None
        self.device = None
        self._loaded = False

    def initialize(self) -> bool:
        """Load the CNN model. Call once at startup."""
        try:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.model, self.classes = load_model(self.device)
            self._loaded = True
            return True
        except Exception as e:
            print(f"Failed to load font identifier model: {e}")
            self._loaded = False
            return False

    @property
    def is_available(self) -> bool:
        return self._loaded and self.model is not None

    def identify_font(self, image: Image.Image, top_k: int = 5) -> List[Tuple[str, float]]:
        """Identify font from PIL image. Returns list of (font_name, confidence)."""
        if not self.is_available:
            raise RuntimeError("Font identifier model not loaded")
        return predict(self.model, image, self.classes, self.device, top_k=top_k)
