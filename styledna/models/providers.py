import torch
import numpy as np
from typing import List
from transformers import AutoModel, AutoTokenizer

class DeBERTaProvider:
    """
    DeBERTa-v3-base wrapper for style embedding extraction.
    Performs a real forward pass to extract the [CLS] token representation.
    """
    def __init__(self, model_name: str = "microsoft/deberta-v3-base"):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()

    def get_embedding(self, text: str) -> np.ndarray:
        """
        Extracts the 768-dimensional [CLS] token embedding from the text.
        """
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512, padding=True).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            # Take the hidden state of the [CLS] token (first token)
            cls_embedding = outputs.last_hidden_state[:, 0, :]

        return cls_embedding.cpu().numpy()[0]
