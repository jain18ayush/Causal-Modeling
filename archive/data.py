import numpy as np
from typing import Tuple, Dict, Optional, List
from dataclasses import dataclass


@dataclass
class Sample:
    """A sample from the SCM with text and latents."""
    text: str
    T: np.ndarray  # topic distribution
    S: float       # sentiment value
    

class TextSCM:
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


def generate_unique_pairs(
    scm: TextSCM,
    n_samples: int,
    p_intervene_T: float = 0.5,
    delta_S_range: Tuple[float, float] = (-0.8, 0.8),
    max_attempts: Optional[int] = None
) -> List[Tuple[str, str, str, Dict]]:
    """
    Generate unique (X, X') pairs with interventions (no duplicates).
    
    Args:
        scm: TextSCM instance
        n_samples: Number of unique pairs to generate
        p_intervene_T: Probability of do(T) intervention (vs do(S))
        delta_S_range: Range for sentiment shifts in do(S)
        max_attempts: Maximum samples to try (default: 5 * n_samples)
        
    Returns:
        List of tuples: (X, X_tilde, intervention_type, metadata)
        where intervention_type in {'T', 'S'}
        and metadata contains latent values for analysis
    """
    if max_attempts is None:
        max_attempts = n_samples * 5
    
    seen_pairs = set()
    unique_pairs = []
    attempts = 0
    
    while len(unique_pairs) < n_samples and attempts < max_attempts:
        # Draw base sample
        base = scm.sample()
        
        # Choose intervention type
        if np.random.rand() < p_intervene_T:
            # do(T): change topic, let sentiment follow causally
            target_topic = np.random.randint(0, scm.m)
            intervened = scm.intervene_T(base, target_topic)
            intervention_type = 'T'
        else:
            # do(S): shift sentiment, keep topic fixed
            delta_S = np.random.uniform(*delta_S_range)
            intervened = scm.intervene_S(base, delta_S)
            intervention_type = 'S'
        
        # Check if pair is unique
        pair_key = (base.text, intervened.text)
        if pair_key not in seen_pairs:
            seen_pairs.add(pair_key)
            
            # Package metadata (useful for evaluation/debugging)
            metadata = {
                'base_T': base.T,
                'base_S': base.S,
                'intervened_T': intervened.T,
                'intervened_S': intervened.S,
                'intervention_type': intervention_type
            }
            
            unique_pairs.append((base.text, intervened.text, intervention_type, metadata))
        
        attempts += 1
    
    if len(unique_pairs) < n_samples:
        print(f"Warning: Only generated {len(unique_pairs)}/{n_samples} unique pairs after {attempts} attempts")
    
    return unique_pairs


# Example usage
if __name__ == "__main__":
    # Initialize SCM
    scm = TextSCM(seed=42)
    
    print("=" * 60)
    print("STRUCTURAL CAUSAL MODEL: Emotional Topics")
    print("=" * 60)
    print(f"\nTopics: {scm.topics}")
    print(f"Sentiment profiles (α): {scm.alpha}")
    print(f"\nGraph: T → S → X  and  T → X")
    
    # Generate some samples
    print("\n" + "=" * 60)
    print("OBSERVATIONAL SAMPLES")
    print("=" * 60)
    for i in range(3):
        sample = scm.sample()
        print(f"\nSample {i+1}:")
        print(f"  Topic dist: {sample.T.round(2)}")
        print(f"  Dominant: {scm.topics[np.argmax(sample.T)]}")
        print(f"  Sentiment: {sample.S:.2f}")
        print(f"  Text: \"{sample.text}\"")
    
    # Generate intervention pairs
    print("\n" + "=" * 60)
    print("INTERVENTION PAIRS")
    print("=" * 60)
    
    pairs = generate_unique_pairs(scm, n_samples=5, p_intervene_T=0.5, delta_S_range=(-0.8, 0.8))
    
    for i, (x, x_tilde, interv_type, meta) in enumerate(pairs):
        print(f"\nPair {i+1}: do({interv_type}) intervention")
        print(f"  Base:       \"{x}\"")
        print(f"  Intervened: \"{x_tilde}\"")
        print(f"  Base S={meta['base_S']:.2f}, Intervened S={meta['intervened_S']:.2f}")
        
        if interv_type == 'T':
            base_topic = scm.topics[np.argmax(meta['base_T'])]
            new_topic = scm.topics[np.argmax(meta['intervened_T'])]
            print(f"  Topic change: {base_topic} → {new_topic}")
    
    # Show ground truth causal structure
    print("\n" + "=" * 60)
    print("GROUND TRUTH CAUSAL STRUCTURE")
    print("=" * 60)
    
    causal_info = scm.get_causal_info()
    print(f"\nGraph: {causal_info['graph_description']}")
    print(f"Topological order: {' → '.join(causal_info['topological_order'])}")
    print(f"\nAdjacency Matrix (W[i,j] = 1 if i → j):")
    print(f"Variables: {causal_info['variable_names']}")
    print(causal_info['adjacency_matrix'])
    print(f"\nTopic → Sentiment weights (α):")
    for topic, alpha_val in zip(scm.topics, causal_info['alpha']):
        print(f"  {topic:12s}: {alpha_val:+.2f}")
    
    # Generate training dataset
    print("\n" + "=" * 60)
    print("GENERATING TRAINING DATASET")
    print("=" * 60)
    
    train_pairs = generate_unique_pairs(scm, n_samples=1000, p_intervene_T=0.5)
    
    # Count intervention types
    n_T = sum(1 for _, _, t, _ in train_pairs if t == 'T')
    n_S = len(train_pairs) - n_T
    
    print(f"\nGenerated {len(train_pairs)} unique pairs:")
    print(f"  do(T): {n_T} pairs ({n_T/len(train_pairs)*100:.1f}%)")
    print(f"  do(S): {n_S} pairs ({n_S/len(train_pairs)*100:.1f}%)")
    print(f"\nReady for embedding with your encoder!")
    print(f"Next step: X_emb, X_tilde_emb = encoder(X), encoder(X_tilde)")
    print(f"\nFor evaluation, compare learned adjacency matrix to:")
    print(f"Ground truth W = \n{causal_info['adjacency_matrix']}")