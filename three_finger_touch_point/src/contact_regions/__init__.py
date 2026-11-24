"""Convert dense contact scores into geometric surface regions."""

from .config import RegionConfig
from .service import extract_contact_regions

__all__ = ["RegionConfig", "extract_contact_regions"]
