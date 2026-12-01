"""
Semantic code representation via CodeBERT and feature fusion.

Uses microsoft/codebert-base for 768-dim embeddings; L2-normalized.
Fusion: F_combined = [software_metrics | codebert_embeddings].
Code is optional (metrics-only when no code column/path).
"""

import numpy as np
import pandas as pd


def generate_codebert_embedding(code_snippet: str, device: str = None) -> np.ndarray:
    """
    Tokenize source code and return 768-dim L2-normalized CodeBERT embedding.
    Uses HuggingFace microsoft/codebert-base. GPU used if available when device is None.
    """
    import torch
    from transformers import AutoTokenizer, AutoModel

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name = "microsoft/codebert-base"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device)
    model.eval()

    # Truncate to model max length
    inputs = tokenizer(
        code_snippet[:512 * 4],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512,
    ).to(device)
    with torch.no_grad():
        out = model(**inputs)
    # [CLS] or mean pool
    hidden = out.last_hidden_state
    emb = hidden[:, 0, :].cpu().numpy().squeeze()
    if emb.ndim == 1:
        pass
    else:
        emb = hidden.mean(dim=1).cpu().numpy().squeeze()
    norm = np.linalg.norm(emb)
    if norm > 0:
        emb = emb / norm
    return emb.astype(np.float32)


def build_combined_features(
    metrics_df: pd.DataFrame,
    code_embeddings: np.ndarray = None,
    metric_columns: list = None,
) -> np.ndarray:
    """
    Combine software metrics and optional CodeBERT embeddings.
    If code_embeddings is None, returns metrics only. Otherwise [metrics | embeddings].
    """
    X = np.asarray(metrics_df if metric_columns is None else metrics_df[metric_columns], dtype=np.float64)
    if code_embeddings is None:
        return X
    code_embeddings = np.asarray(code_embeddings)
    if code_embeddings.ndim == 1:
        code_embeddings = code_embeddings.reshape(1, -1)
    if len(code_embeddings) != len(X):
        raise ValueError("code_embeddings length must match metrics_df rows")
    return np.hstack([X, code_embeddings])
