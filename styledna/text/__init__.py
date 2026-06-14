import spacy
from typing import Optional
from styledna.core.types import StyleVector
from .lexical import extract_lexical_features
from .syntactic import extract_syntactic_features
from .character import extract_character_features
from .structural import extract_structural_features
from .semantic import extract_semantic_features
from .idiosyncratic import extract_idiosyncratic_features

# We can load the model lazily
_nlp: Optional[spacy.Language] = None

def get_nlp() -> spacy.Language:
    global _nlp
    if _nlp is None:
        _nlp = spacy.load("en_core_web_lg")
    return _nlp

def extract_text_style_vector(text: str) -> StyleVector:
    """
    Main entry point for extracting the 6-layer text StyleVector.
    """
    nlp = get_nlp()
    doc = nlp(text)
    tokens = [token.text for token in doc]

    return StyleVector(
        lexical=extract_lexical_features(tokens, text),
        syntactic=extract_syntactic_features(doc),
        character=extract_character_features(text),
        structural=extract_structural_features(text),
        semantic=extract_semantic_features(doc, text),
        idiosyncratic=extract_idiosyncratic_features(tokens, text, doc)
    )

__all__ = [
    "extract_text_style_vector",
    "extract_lexical_features",
    "extract_syntactic_features",
    "extract_character_features",
    "extract_structural_features",
    "extract_semantic_features",
    "extract_idiosyncratic_features"
]
