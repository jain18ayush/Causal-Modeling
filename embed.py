import numpy as np
import torch
import torch.nn as nn
from typing import List, Tuple, Optional, Dict
from transformers import AutoTokenizer, AutoModel

import numpy as np
from typing import Tuple, Dict, Optional, List
from dataclasses import dataclass
from scm import SimpleSCM, WideSCM
    
def generate_unique_pairs(
    scm,
    n_samples: int,
    intervention_probs: Optional[Dict[str, float]] = None,
    delta_ranges: Optional[Dict[str, Tuple[float, float]]] = None,
    max_attempts: Optional[int] = None
) -> List[Tuple[str, str, str, Dict]]:
    """
    Generate unique (X, X') pairs with interventions (no duplicates).
    Works with any BaseTextSCM subclass.
    
    Args:
        scm: Any TextSCM instance (original or wide)
        n_samples: Number of unique pairs to generate
        intervention_probs: Dict mapping var names to intervention probabilities
        delta_ranges: Dict mapping var names to (min, max) shift ranges
        max_attempts: Maximum samples to try (default: 5 * n_samples)
        
    Returns:
        List of tuples: (X, X_tilde, intervention_type, metadata)
    """
    if max_attempts is None:
        max_attempts = n_samples * 5
    
    # Default intervention probabilities
    if intervention_probs is None:
        if isinstance(scm, WideSCM):
            intervention_probs = {
                'T': 0.3, 'S': 0.15, 'F': 0.15, 'L': 0.1,
                'E': 0.1, 'C': 0.1, 'D': 0.1
            }
        else:
            # Assume simple SCM with T and S
            intervention_probs = {'T': 0.5, 'S': 0.5}
    
    # Default delta ranges
    if delta_ranges is None:
        delta_ranges = {
            'S': (-0.8, 0.8), 'F': (-0.8, 0.8), 'L': (-0.5, 0.5),
            'E': (-0.5, 0.5), 'C': (-0.5, 0.5), 'D': (-0.5, 0.5)
        }
    
    # Normalize probabilities
    total_prob = sum(intervention_probs.values())
    intervention_probs = {k: v/total_prob for k, v in intervention_probs.items()}
    
    seen_pairs = set()
    unique_pairs = []
    
    from tqdm import tqdm
    for _ in tqdm(range(max_attempts), desc="Generating unique pairs"):
        if len(unique_pairs) >= n_samples:
            break
        
        # Draw base sample
        base = scm.sample()
        
        # Choose intervention type
        var_name = np.random.choice(
            list(intervention_probs.keys()),
            p=list(intervention_probs.values())
        )
        
        # Perform intervention
        if var_name == 'T':
            if isinstance(scm, WideSCM):
                target_topic = np.random.randint(0, scm.m)
                intervened = scm.intervene(base, 'T', target_topic_idx=target_topic)
            else:
                # Assume original SCM with intervene_T method
                target_topic = np.random.randint(0, scm.m)
                intervened = scm.intervene_T(base, target_topic)
        else:
            # Delta intervention
            delta = np.random.uniform(*delta_ranges[var_name])
            intervened = scm.intervene(base, var_name, delta=delta)
        
        # Check if pair is unique
        pair_key = (base.text, intervened.text)
        if pair_key not in seen_pairs and base.text != intervened.text:
            seen_pairs.add(pair_key)
            
            metadata = {
                'base_latents': base.latents,
                'intervened_latents': intervened.latents,
                'intervention_type': var_name
            }
            
            unique_pairs.append((base.text, intervened.text, var_name, metadata))
    
    if len(unique_pairs) < n_samples:
        print(f"Warning: Only generated {len(unique_pairs)}/{n_samples} unique pairs after {max_attempts} attempts")
    
    return unique_pairs


class TextEmbedder:
    """
    Embed text using pretrained language models.
    Supports multiple embedding strategies.
    """
    
    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: Optional[str] = None,
        pooling: str = "mean"
    ):
        """
        Args:
            model_name: HuggingFace model name
                - "sentence-transformers/all-MiniLM-L6-v2" (384-dim, fast)
                - "sentence-transformers/all-mpnet-base-v2" (768-dim, better)
                - "bert-base-uncased" (768-dim, classic)
            device: 'cuda', 'cpu', or None (auto-detect)
            pooling: How to pool token embeddings ('mean', 'cls', 'max')
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.pooling = pooling
        
        print(f"Loading model: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
        
        # Get embedding dimension
        with torch.no_grad():
            dummy_input = self.tokenizer("test", return_tensors="pt", padding=True).to(self.device)
            dummy_output = self.model(**dummy_input)
            self.embedding_dim = self._pool(dummy_output).shape[-1]
        
        print(f"Embedding dimension: {self.embedding_dim}")
    
    def embed(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Embed a list of texts.
        
        Args:
            texts: List of text strings
            batch_size: Batch size for processing
            
        Returns:
            Array of shape (n_texts, embedding_dim)
        """
        embeddings = []
        
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = texts[i:i + batch_size]
                
                # Tokenize
                inputs = self.tokenizer(
                    batch,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=128
                ).to(self.device)
                
                # Get embeddings
                outputs = self.model(**inputs)
                batch_embeddings = self._pool(outputs)
                
                embeddings.append(batch_embeddings.cpu().numpy())
        
        return np.vstack(embeddings)
    
    def _pool(self, model_output) -> torch.Tensor:
        """Pool token embeddings to get sentence embedding."""
        if self.pooling == "mean":
            # Mean pooling over tokens
            return model_output.last_hidden_state.mean(dim=1)
        elif self.pooling == "cls":
            # Use [CLS] token
            return model_output.last_hidden_state[:, 0, :]
        elif self.pooling == "max":
            # Max pooling over tokens
            return model_output.last_hidden_state.max(dim=1)[0]
        else:
            raise ValueError(f"Unknown pooling: {self.pooling}")


def embed_scm_pairs(
    pairs: List[Tuple[str, str, str, Dict]],
    embedder: TextEmbedder,
    batch_size: int = 32
) -> Tuple[np.ndarray, np.ndarray, List[str], List[Dict]]:
    """
    Embed (X, X') pairs from SCM for training.
    
    Args:
        pairs: List of (X, X_tilde, intervention_type, metadata) from generate_unique_pairs()
        embedder: TextEmbedder instance
        batch_size: Batch size for embedding
        
    Returns:
        X_emb: Array of shape (n_pairs, embedding_dim) - base embeddings
        X_tilde_emb: Array of shape (n_pairs, embedding_dim) - intervened embeddings
        intervention_types: List of 'T' or 'S' labels (for evaluation only)
        metadata: List of metadata dicts (for evaluation only)
    """
    # Extract texts
    X_texts = [x for x, _, _, _ in pairs]
    X_tilde_texts = [x_tilde for _, x_tilde, _, _ in pairs]
    intervention_types = [interv_type for _, _, interv_type, _ in pairs]
    metadata = [meta for _, _, _, meta in pairs]
    
    print(f"Embedding {len(pairs)} pairs...")
    
    # Embed both sets
    X_emb = embedder.embed(X_texts, batch_size=batch_size)
    X_tilde_emb = embedder.embed(X_tilde_texts, batch_size=batch_size)
    
    print(f"Embeddings shape: {X_emb.shape}")
    
    return X_emb, X_tilde_emb, intervention_types, metadata


# Alternative: Simple averaged word embeddings (faster, no dependencies)
class SimpleWordEmbedder:
    """
    Simple averaged word embeddings using GloVe or random embeddings.
    Good for quick prototyping without downloading large models.
    """
    
    def __init__(self, embedding_dim: int = 300, vocab_size: int = 10000):
        """
        Args:
            embedding_dim: Dimension of word embeddings
            vocab_size: Size of vocabulary
        """
        self.embedding_dim = embedding_dim
        self.word_to_idx = {}
        self.embeddings = np.random.randn(vocab_size, embedding_dim) * 0.1
        self.next_idx = 0
    
    def embed(self, texts: List[str]) -> np.ndarray:
        """
        Embed texts by averaging word embeddings.
        
        Args:
            texts: List of text strings
            
        Returns:
            Array of shape (n_texts, embedding_dim)
        """
        embeddings = []
        
        for text in texts:
            words = text.lower().split()
            word_embeddings = []
            
            for word in words:
                if word not in self.word_to_idx:
                    if self.next_idx < len(self.embeddings):
                        self.word_to_idx[word] = self.next_idx
                        self.next_idx += 1
                    else:
                        # Vocab full, use unknown token
                        self.word_to_idx[word] = 0
                
                idx = self.word_to_idx[word]
                word_embeddings.append(self.embeddings[idx])
            
            # Average word embeddings
            if word_embeddings:
                text_embedding = np.mean(word_embeddings, axis=0)
            else:
                text_embedding = np.zeros(self.embedding_dim)
            
            embeddings.append(text_embedding)
        
        return np.array(embeddings)


# Example usage
if __name__ == "__main__":
    
    print("=" * 60)
    print("TEXT EMBEDDING PIPELINE")
    print("=" * 60)
    
    # Generate SCM data
    scm = WideSCM(seed=42)
    # Test a sample from the WideSCM and print its text and latents
    sample = scm.sample()
    pairs = generate_unique_pairs(scm, n_samples=1000)
    
    # Option 1: Use pretrained transformer (recommended)
    print("\n" + "=" * 60)
    print("OPTION 1: Pretrained Transformer Embeddings")
    print("=" * 60)
    
    embedder = TextEmbedder(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        pooling="mean"
    )
    
    X_emb, X_tilde_emb, intervention_types, metadata = embed_scm_pairs(
        pairs,
        embedder,
        batch_size=32
    )
    
    print(f"\nEmbedded pairs:")
    print(f"  X shape: {X_emb.shape}")
    print(f"  X_tilde shape: {X_tilde_emb.shape}")
    print(f"  Embedding dim: {X_emb.shape[1]}")
    
    # Check embedding differences
    diffs = np.linalg.norm(X_emb - X_tilde_emb, axis=1)
    print(f"\nEmbedding distances (L2 norm):")
    print(f"  Mean: {diffs.mean():.3f}")
    print(f"  Min:  {diffs.min():.3f}")
    print(f"  Max:  {diffs.max():.3f}")
    
    # Compare do(T) vs do(S) distances
    T_diffs = [diffs[i] for i, t in enumerate(intervention_types) if t == 'T']
    S_diffs = [diffs[i] for i, t in enumerate(intervention_types) if t == 'S']
    print(f"\nDistance by intervention type:")
    print(f"  do(T): {np.mean(T_diffs):.3f} ± {np.std(T_diffs):.3f}")
    print(f"  do(S): {np.mean(S_diffs):.3f} ± {np.std(S_diffs):.3f}")
        
    # Ready for WSCRL/ILCM
    print("\n" + "=" * 60)
    print("READY FOR CAUSAL REPRESENTATION LEARNING")
    print("=" * 60)
    print(f"""
        Next steps:
        1. Train WSCRL/ILCM on (X_emb, X_tilde_emb)
        2. WSCRL learns latent variables z1, z2 and adjacency matrix W
        3. Compare learned W to ground truth:
        
        Ground truth:
        {scm.get_causal_matrix()}
        
        4. Evaluate using intervention_types (but don't train on them!)
        5. Check if WSCRL correctly identifies:
        - do(T) changes both z1 and z2 (causal effect)
        - do(S) changes only z2 (direct intervention)
        """)
    
