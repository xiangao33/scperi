"""scPERI: RNA-to-protein prediction with protein-specific feature routing."""
from .api import SCPeri
from .data import first_fold_split
__version__ = "0.1.0"
__all__ = ["SCPeri", "first_fold_split"]
