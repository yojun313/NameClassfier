"""Linear SVM on character TF-IDF, surname-role features and style-profile scores (Minsu Kim)."""

from .model import LABELS, load, margins, predict
from .profiles import CharacterProfiles, StyleVectorizer
from .roles import RoleVectorizer
from .text import normalize

__all__ = [
    "LABELS",
    "CharacterProfiles",
    "RoleVectorizer",
    "StyleVectorizer",
    "load",
    "margins",
    "normalize",
    "predict",
]
