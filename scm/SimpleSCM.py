from .base import BaseTextSCM, Sample
from typing import Optional, List, Dict
import numpy as np


class SimpleSCM(BaseTextSCM):
    """
    Structural Causal Model for text generation with emotional topics.
    
    Graph: T → S → X and T → X
    
    Variables:
        T: topic simplex (5 topics with emotional valences)
        S: sentiment valence in [-1, 1]
        X: generated text string
    """
    
    def __init__(
        self,
        topics: Optional[List[str]] = None,
        alpha: Optional[np.ndarray] = None,
        sigma_S: float = 0.1,
        seed: Optional[int] = None
    ):
        """
        Args:
            topics: List of topic names (default: emotional topics)
            alpha: Topic sentiment profiles (default: matches emotional topics)
            sigma_S: Noise std for sentiment
            seed: Random seed for reproducibility
        """
        if seed is not None:
            np.random.seed(seed)
        
        # Default: emotionally-charged topics
        self.topics = topics or [
            "tragedy",
            "conflict", 
            "routine",
            "achievement",
            "celebration"
        ]
        
        # Topic sentiment profiles (T → S causal effect)
        self.alpha = alpha if alpha is not None else np.array([
            -0.9,  # tragedy → very negative
            -0.4,  # conflict → negative
            0.0,   # routine → neutral
            0.5,   # achievement → positive
            0.9    # celebration → very positive
        ])
        
        self.m = len(self.topics)
        self.sigma_S = sigma_S
        
        # Subject matter for each topic (for text variety)
        self.subjects = {
            "tragedy": ["the accident", "the loss", "the disaster"],
            "conflict": ["the argument", "the dispute", "the tension"],
            "routine": ["the meeting", "the commute", "the task"],
            "achievement": ["the promotion", "the victory", "the breakthrough"],
            "celebration": ["the wedding", "the festival", "the reunion"]
        }
        
        # Sentiment descriptors (binned by S value)
        self.sentiment_words = [
            "devastating",    # S < -0.6
            "unfortunate",    # -0.6 ≤ S < -0.2
            "unremarkable",   # -0.2 ≤ S < 0.2
            "uplifting",      # 0.2 ≤ S < 0.6
            "wonderful"       # S ≥ 0.6
        ]
        self.sentiment_thresholds = [-0.6, -0.2, 0.2, 0.6]
        
        # Multiple templates for variety (15+ templates)
        self.templates = [
            "Reflecting on {subject}, it was {feeling}.",
            "{subject_cap} was {feeling}.",
            "I found {subject} to be {feeling}.",
            "When I think about {subject}, I feel it was {feeling}.",
            "{subject_cap} turned out {feeling}.",
            "My experience with {subject} was {feeling}.",
            "Looking back on {subject}, it was {feeling}.",
            "{subject_cap} proved to be {feeling}.",
            "I remember {subject} as {feeling}.",
            "In retrospect, {subject} was {feeling}.",
            "{subject_cap} ended up being {feeling}.",
            "I would describe {subject} as {feeling}.",
            "Considering {subject}, it was {feeling}.",
            "{subject_cap} felt {feeling}.",
            "Overall, {subject} was {feeling}.",
            "From my perspective, {subject} was {feeling}.",
            "{subject_cap} seemed {feeling}.",
            "I recall {subject} being {feeling}.",
        ]
    
    def sample(self) -> Sample:
        """Draw a sample from the observational distribution P(T, S, X)."""
        # Exogenous noise
        eps_T = np.random.randn(self.m)
        eps_S = np.random.randn() * self.sigma_S
        
        # Topic (softmax normalization)
        T = self._softmax(eps_T)
        
        # Sentiment (causally determined by T)
        S = np.dot(self.alpha, T) + eps_S
        S = np.clip(S, -1.0, 1.0)
        
        # Render text
        X = self._render_text(T, S)
        
        return Sample(text=X, T=T, S=S)
    
    def intervene_T(self, base_sample: Sample, target_topic_idx: int) -> Sample:
        """
        Perform do(T) intervention: set topic to target, recompute S causally.
        
        Args:
            base_sample: Original sample
            target_topic_idx: Index of target topic (0-4)
            
        Returns:
            Intervened sample with new T, causally-updated S, and new text
        """
        # Set topic to one-hot (pure intervention)
        T_new = np.zeros(self.m)
        T_new[target_topic_idx] = 1.0
        
        # Recompute sentiment causally (with small fresh noise)
        eps_S_new = np.random.randn() * self.sigma_S
        S_new = np.dot(self.alpha, T_new) + eps_S_new
        S_new = np.clip(S_new, -1.0, 1.0)
        
        # Render new text
        X_new = self._render_text(T_new, S_new)
        
        return Sample(text=X_new, T=T_new, S=S_new)
    
    def intervene_S(self, base_sample: Sample, delta_S: float) -> Sample:
        """
        Perform do(S) intervention: shift sentiment, keep topic fixed.
        
        Args:
            base_sample: Original sample
            delta_S: Sentiment shift amount
            
        Returns:
            Intervened sample with fixed T, shifted S, and new text
        """
        # Keep topic fixed
        T_new = base_sample.T.copy()
        
        # Shift sentiment (breaking causal link from T)
        S_new = base_sample.S + delta_S
        S_new = np.clip(S_new, -1.0, 1.0)
        
        # Render new text
        X_new = self._render_text(T_new, S_new)
        
        return Sample(text=X_new, T=T_new, S=S_new)
    
    def _render_text(self, T: np.ndarray, S: float) -> str:
        """
        Render text from latents (mostly deterministic).
        
        Args:
            T: Topic distribution
            S: Sentiment value
            
        Returns:
            Generated text string
        """
        # Select dominant topic
        topic_idx = np.argmax(T)
        topic_name = self.topics[topic_idx]
        
        # Select subject (deterministic based on S for consistency)
        subject_list = self.subjects[topic_name]
        subject_idx = int(abs(S * 1000)) % len(subject_list)
        subject = subject_list[subject_idx]
        
        # Select sentiment word (binned by thresholds)
        sent_idx = sum(S > threshold for threshold in self.sentiment_thresholds)
        feeling = self.sentiment_words[sent_idx]
        
        # Select template (deterministic based on hash of T and S)
        template_idx = int(abs(hash((tuple(T), S))) % len(self.templates))
        template = self.templates[template_idx]
        
        # Format template
        subject_cap = subject[0].upper() + subject[1:] if subject else ""
        text = template.format(subject=subject, subject_cap=subject_cap, feeling=feeling)
        
        return text
    
    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        """Numerically stable softmax."""
        exp_x = np.exp(x - np.max(x))
        return exp_x / exp_x.sum()
    
    def get_causal_matrix(self) -> np.ndarray:
        """
        Get the ground truth causal adjacency matrix.
        
        Returns:
            Adjacency matrix W where W[i,j] = 1 if i → j
            Order: [T, S] (dimension 2x2 for the latent variables)
            
            W = [[0, 1],   # T → S
                 [0, 0]]   # S → (nothing)
        """
        # For the latent variables T and S
        W = np.array([
            [0, 1],  # T (row 0): causes S (col 1)
            [0, 0]   # S (row 1): causes nothing
        ])
        return W
    
    def get_causal_info(self) -> Dict:
        """
        Get comprehensive causal information for comparison with learned models.
        
        Returns:
            Dictionary containing:
            - adjacency_matrix: 2x2 binary matrix for T → S → X
            - alpha: topic sentiment profiles (ground truth T → S weights)
            - variable_names: ['T', 'S']
            - graph_description: string describing the causal graph
        """
        return {
            'adjacency_matrix': self.get_causal_matrix(),
            'alpha': self.alpha.copy(),
            'variable_names': ['T', 'S'],
            'graph_description': 'T → S → X and T → X (T causes S, both cause X)',
            'topological_order': ['T', 'S', 'X']
        }
