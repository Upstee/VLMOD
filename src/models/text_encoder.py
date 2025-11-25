import os
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')

import torch
import torch.nn as nn
from typing import List, Optional
import open_clip


class CLIPTextEncoder:
    def __init__(self, model_name: str = 'ViT-B-32', pretrained: str = 'openai'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained
        )
        self.model = self.model.to(self.device)
        self.model.eval()
        
        self.tokenizer = open_clip.get_tokenizer(model_name)
    
    @torch.no_grad()
    def encode(self, texts: List[str]) -> torch.Tensor:
        if isinstance(texts, str):
            texts = [texts]
        
        tokens = self.tokenizer(texts).to(self.device)
        text_features = self.model.encode_text(tokens)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        
        return text_features
    
    @torch.no_grad()
    def encode_batch(self, texts: List[str], batch_size: int = 32) -> torch.Tensor:
        all_features = []
        
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            batch_features = self.encode(batch_texts)
            all_features.append(batch_features.cpu())
        
        return torch.cat(all_features, dim=0)
    
    def get_feature_dim(self) -> int:
        dummy_text = ["test"]
        features = self.encode(dummy_text)
        return features.shape[-1]


class BERTTextEncoder:
    def __init__(self, model_name: str = 'bert-base-uncased'):
        from transformers import AutoTokenizer, AutoModel
        
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
    
    @torch.no_grad()
    def encode(self, texts: List[str]) -> torch.Tensor:
        if isinstance(texts, str):
            texts = [texts]
        
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors='pt'
        ).to(self.device)
        
        outputs = self.model(**encoded)
        features = outputs.last_hidden_state[:, 0, :]
        features = features / features.norm(dim=-1, keepdim=True)
        
        return features
    
    def get_feature_dim(self) -> int:
        """Get the dimension of text features."""
        return self.model.config.hidden_size


def get_text_encoder(encoder_type: str = 'clip', **kwargs):
    if encoder_type.lower() == 'clip':
        return CLIPTextEncoder(**kwargs)
    elif encoder_type.lower() == 'bert':
        return BERTTextEncoder(**kwargs)
    else:
        raise ValueError(f"Unknown encoder type: {encoder_type}")

