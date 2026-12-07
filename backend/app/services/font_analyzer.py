"""Font analyzer using CNN (EfficientNet-B0) font identification."""

import io
import logging
from typing import Tuple, List

from PIL import Image

from ..models.font_models import (
    FontCharacteristics, CyrillicFeatures, FontMatch, FontInfo, FontCategory
)
from .font_identifier_service import FontIdentifierService

logger = logging.getLogger(__name__)


def _default_characteristics() -> FontCharacteristics:
    """Default characteristics when CNN doesn't provide detailed analysis."""
    return FontCharacteristics(
        has_serifs=False,
        stroke_width=0.5,
        contrast=0.5,
        slant=0.0,
        cyrillic_features=CyrillicFeatures(),
        x_height=0.5,
        cap_height=0.7,
        ascender=0.8,
        descender=0.2,
        letter_spacing=0.5,
        word_spacing=0.5,
        density=0.5,
    )


def _font_name_to_info(name: str) -> FontInfo:
    """Create FontInfo from a font family name returned by the CNN."""
    return FontInfo(
        name=name,
        category=FontCategory.SANS_SERIF,
        characteristics=_default_characteristics(),
        popularity=0.5,
        cyrillic_support=True,
    )


class FontAnalyzer:
    """Font analyzer using CNN classification."""

    def __init__(self):
        self.identifier = FontIdentifierService()
        self._initialized = False

    def initialize(self) -> bool:
        """Load the CNN model. Call once at startup."""
        if self.identifier.initialize():
            self._initialized = True
            logger.info("FontAnalyzer: CNN model loaded successfully")
            return True
        logger.error("FontAnalyzer: Failed to load CNN model")
        return False

    @property
    def is_ready(self) -> bool:
        return self._initialized and self.identifier.is_available

    async def analyze_image_visual(
        self,
        image_bytes: bytes,
        max_results: int = 5,
        quick_mode: bool = False,
    ) -> Tuple[List[FontMatch], str, str]:
        """
        Analyze image and identify font using CNN.

        Returns:
            (matches, message, empty_string)
        """
        if not self.is_ready:
            raise RuntimeError("Font identifier model not loaded")

        try:
            img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        except Exception as e:
            raise ValueError(f"Invalid image: {e}")

        results = self.identifier.identify_font(img, top_k=max_results)

        matches = []
        for font_name, confidence in results:
            font_info = _font_name_to_info(font_name)
            matches.append(FontMatch(
                font_info=font_info,
                confidence=confidence,
                match_details={"method": "cnn_classifier"},
            ))

        message = f"Found {len(matches)} font matches"
        return matches, message, ""
