from typing import Dict, Any, List
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import spacy

def compute_sentiment_trajectory(doc: spacy.tokens.Doc) -> List[float]:
    """
    Sentence-level sentiment arc using VADER.
    """
    analyzer = SentimentIntensityAnalyzer()
    trajectory = []

    for sent in doc.sents:
        scores = analyzer.polarity_scores(sent.text)
        trajectory.append(scores['compound'])

    return trajectory

def compute_liwc_scores(text: str) -> Dict[str, float]:
    """
    Stub for Linguistic Inquiry and Word Count (LIWC).
    Requires proprietary/paid dictionary.
    Source: PAN 2024 Voight-Kampff
    """
    return {"stub_liwc_emo": 0.1, "stub_liwc_cog": 0.2, "stub_liwc_soc": 0.05}

def compute_lda_topics(text: str) -> Dict[str, float]:
    """
    Stub for Latent Dirichlet Allocation (LDA) topic distributions.
    Requires a pre-trained topic model.
    Source: Ding et al. 2017
    """
    return {"stub_topic_1": 0.8, "stub_topic_2": 0.2}

def extract_semantic_features(doc: spacy.tokens.Doc, text: str) -> Dict[str, Any]:
    """
    Layer 5: Semantic/Topical Parameters
    """
    return {
        "sentiment_trajectory": compute_sentiment_trajectory(doc),
        "liwc_scores": compute_liwc_scores(text),
        "lda_topics": compute_lda_topics(text)
    }
