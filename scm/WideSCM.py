from base import BaseTextSCM
from typing import Optional, List, Dict
import numpy as np

class WideMultiBranchSCM(BaseTextSCM):
    """
    Wide multi-branch SCM with parallel pathways.
    
    Graph: T → {S, F, L} → {E, C, D} → X
    
    Variables:
        T: topic simplex (5 topics)
        S: sentiment valence in [-1, 1]
        F: formality level in [-1, 1]
        L: length preference in [0, 1]
        E: emotion intensity in [0, 1]
        C: complexity in [0, 1]
        D: detail level in [0, 1]
        X: generated text string
    """
    
    def __init__(
        self,
        topics: Optional[List[str]] = None,
        sigma: float = 0.1,
        seed: Optional[int] = None
    ):
        """
        Args:
            topics: List of topic names
            sigma: Noise std for all variables
            seed: Random seed for reproducibility
        """
        super().__init__(seed)
        
        self.topics = topics or [
            "tragedy",
            "conflict", 
            "routine",
            "achievement",
            "celebration"
        ]
        self.m = len(self.topics)
        self.sigma = sigma
        
        # T → S causal weights (sentiment profiles)
        self.alpha_S = np.array([-0.9, -0.4, 0.0, 0.5, 0.9])
        
        # T → F causal weights (formality profiles)
        self.alpha_F = np.array([0.6, 0.3, 0.0, 0.4, -0.3])  # tragedy formal, celebration casual
        
        # T → L causal weights (length profiles)
        self.alpha_L = np.array([0.3, 0.4, 0.2, 0.6, 0.7])  # celebration tends verbose
        
        # Layer 2 → Layer 3 weights
        self.beta_E = 0.8  # S → E (sentiment drives emotion intensity)
        self.beta_C_S = 0.3  # S → C (sentiment affects complexity)
        self.beta_C_F = 0.6  # F → C (formality drives complexity)
        self.beta_D_F = 0.4  # F → D (formality affects detail)
        self.beta_D_L = 0.7  # L → D (length preference drives detail)
        
        # Content pools for text generation
        self.subjects = {
            "tragedy": ["the accident", "the loss", "the disaster", "the catastrophe"],
            "conflict": ["the argument", "the dispute", "the tension", "the confrontation"],
            "routine": ["the meeting", "the commute", "the task", "the workday"],
            "achievement": ["the promotion", "the victory", "the breakthrough", "the success"],
            "celebration": ["the wedding", "the festival", "the reunion", "the party"]
        }
        
        # Sentiment words (binned by S)
        self.sentiment_words = {
            "very_negative": ["devastating", "catastrophic", "tragic", "horrific"],
            "negative": ["unfortunate", "disappointing", "regrettable", "troubling"],
            "neutral": ["unremarkable", "ordinary", "routine", "standard"],
            "positive": ["uplifting", "encouraging", "pleasant", "satisfying"],
            "very_positive": ["wonderful", "magnificent", "extraordinary", "spectacular"]
        }
        self.sentiment_thresholds = [-0.6, -0.2, 0.2, 0.6]
        
        # Formality modifiers
        self.formality_styles = {
            "very_casual": ["honestly", "like", "kinda", "pretty much"],
            "casual": ["really", "quite", "I think", "I felt"],
            "neutral": ["certainly", "notably", "clearly", "indeed"],
            "formal": ["undoubtedly", "evidently", "substantially", "considerably"],
            "very_formal": ["unequivocally", "indubitably", "manifestly", "demonstrably"]
        }
        self.formality_thresholds = [-0.6, -0.2, 0.2, 0.6]
        
        # Intensity modifiers (based on E)
        self.intensity_modifiers = ["", "somewhat", "quite", "very", "extremely"]
        
        # Detail phrases (based on D)
        self.detail_additions = [
            "",
            "It happened recently.",
            "It happened recently. The impact was noticeable.",
            "It happened recently. The impact was noticeable. Many were affected.",
            "It happened recently. The impact was noticeable. Many were affected. The situation evolved quickly."
        ]
    
    def sample(self) -> Sample:
        """Draw a sample from the observational distribution P(T, S, F, L, E, C, D, X)."""
        # Exogenous noise
        eps_T = np.random.randn(self.m)
        eps_S = np.random.randn() * self.sigma
        eps_F = np.random.randn() * self.sigma
        eps_L = np.random.randn() * self.sigma
        eps_E = np.random.randn() * self.sigma
        eps_C = np.random.randn() * self.sigma
        eps_D = np.random.randn() * self.sigma
        
        # Layer 1: Topic
        T = self._softmax(eps_T)
        
        # Layer 2: First branch (causally determined by T)
        S = np.dot(self.alpha_S, T) + eps_S
        S = np.clip(S, -1.0, 1.0)
        
        F = np.dot(self.alpha_F, T) + eps_F
        F = np.clip(F, -1.0, 1.0)
        
        L = np.dot(self.alpha_L, T) + eps_L
        L = np.clip(L, 0.0, 1.0)
        
        # Layer 3: Second branch (causally determined by Layer 2)
        E = self.beta_E * abs(S) + eps_E
        E = np.clip(E, 0.0, 1.0)
        
        C = self.beta_C_S * abs(S) + self.beta_C_F * abs(F) + eps_C
        C = np.clip(C, 0.0, 1.0)
        
        D = self.beta_D_F * abs(F) + self.beta_D_L * L + eps_D
        D = np.clip(D, 0.0, 1.0)
        
        # Render text
        X = self._render_text(T, S, F, L, E, C, D)
        
        latents = {
            'T': T, 'S': S, 'F': F, 'L': L,
            'E': E, 'C': C, 'D': D
        }
        
        return Sample(text=X, latents=latents)
    
    def intervene(self, base_sample: Sample, var_name: str, **kwargs) -> Sample:
        """
        Perform intervention on a variable.
        
        Args:
            base_sample: Original sample
            var_name: Variable to intervene on ('T', 'S', 'F', 'L', 'E', 'C', 'D')
            **kwargs: Intervention-specific parameters
                For 'T': target_topic_idx (int)
                For others: delta (float) to shift value
        """
        if var_name == 'T':
            return self._intervene_T(base_sample, kwargs.get('target_topic_idx', 0))
        elif var_name in ['S', 'F', 'L']:
            return self._intervene_layer2(base_sample, var_name, kwargs.get('delta', 0.0))
        elif var_name in ['E', 'C', 'D']:
            return self._intervene_layer3(base_sample, var_name, kwargs.get('delta', 0.0))
        else:
            raise ValueError(f"Unknown variable: {var_name}")
    
    def _intervene_T(self, base_sample: Sample, target_topic_idx: int) -> Sample:
        """Intervene on T: recompute all downstream variables causally."""
        # Set topic to one-hot
        T_new = np.zeros(self.m)
        T_new[target_topic_idx] = 1.0
        
        # Recompute Layer 2 causally
        eps_S = np.random.randn() * self.sigma
        S_new = np.dot(self.alpha_S, T_new) + eps_S
        S_new = np.clip(S_new, -1.0, 1.0)
        
        eps_F = np.random.randn() * self.sigma
        F_new = np.dot(self.alpha_F, T_new) + eps_F
        F_new = np.clip(F_new, -1.0, 1.0)
        
        eps_L = np.random.randn() * self.sigma
        L_new = np.dot(self.alpha_L, T_new) + eps_L
        L_new = np.clip(L_new, 0.0, 1.0)
        
        # Recompute Layer 3 causally
        eps_E = np.random.randn() * self.sigma
        E_new = self.beta_E * abs(S_new) + eps_E
        E_new = np.clip(E_new, 0.0, 1.0)
        
        eps_C = np.random.randn() * self.sigma
        C_new = self.beta_C_S * abs(S_new) + self.beta_C_F * abs(F_new) + eps_C
        C_new = np.clip(C_new, 0.0, 1.0)
        
        eps_D = np.random.randn() * self.sigma
        D_new = self.beta_D_F * abs(F_new) + self.beta_D_L * L_new + eps_D
        D_new = np.clip(D_new, 0.0, 1.0)
        
        X_new = self._render_text(T_new, S_new, F_new, L_new, E_new, C_new, D_new)
        
        latents = {
            'T': T_new, 'S': S_new, 'F': F_new, 'L': L_new,
            'E': E_new, 'C': C_new, 'D': D_new
        }
        
        return Sample(text=X_new, latents=latents)
    
    def _intervene_layer2(self, base_sample: Sample, var_name: str, delta: float) -> Sample:
        """Intervene on Layer 2 variable: keep T fixed, recompute Layer 3."""
        T_new = base_sample.latents['T'].copy()
        S_new = base_sample.latents['S']
        F_new = base_sample.latents['F']
        L_new = base_sample.latents['L']
        
        # Apply intervention
        if var_name == 'S':
            S_new = np.clip(S_new + delta, -1.0, 1.0)
        elif var_name == 'F':
            F_new = np.clip(F_new + delta, -1.0, 1.0)
        elif var_name == 'L':
            L_new = np.clip(L_new + delta, 0.0, 1.0)
        
        # Recompute Layer 3 causally
        eps_E = np.random.randn() * self.sigma
        E_new = self.beta_E * abs(S_new) + eps_E
        E_new = np.clip(E_new, 0.0, 1.0)
        
        eps_C = np.random.randn() * self.sigma
        C_new = self.beta_C_S * abs(S_new) + self.beta_C_F * abs(F_new) + eps_C
        C_new = np.clip(C_new, 0.0, 1.0)
        
        eps_D = np.random.randn() * self.sigma
        D_new = self.beta_D_F * abs(F_new) + self.beta_D_L * L_new + eps_D
        D_new = np.clip(D_new, 0.0, 1.0)
        
        X_new = self._render_text(T_new, S_new, F_new, L_new, E_new, C_new, D_new)
        
        latents = {
            'T': T_new, 'S': S_new, 'F': F_new, 'L': L_new,
            'E': E_new, 'C': C_new, 'D': D_new
        }
        
        return Sample(text=X_new, latents=latents)
    
    def _intervene_layer3(self, base_sample: Sample, var_name: str, delta: float) -> Sample:
        """Intervene on Layer 3 variable: keep T and Layer 2 fixed."""
        T_new = base_sample.latents['T'].copy()
        S_new = base_sample.latents['S']
        F_new = base_sample.latents['F']
        L_new = base_sample.latents['L']
        E_new = base_sample.latents['E']
        C_new = base_sample.latents['C']
        D_new = base_sample.latents['D']
        
        # Apply intervention
        if var_name == 'E':
            E_new = np.clip(E_new + delta, 0.0, 1.0)
        elif var_name == 'C':
            C_new = np.clip(C_new + delta, 0.0, 1.0)
        elif var_name == 'D':
            D_new = np.clip(D_new + delta, 0.0, 1.0)
        
        X_new = self._render_text(T_new, S_new, F_new, L_new, E_new, C_new, D_new)
        
        latents = {
            'T': T_new, 'S': S_new, 'F': F_new, 'L': L_new,
            'E': E_new, 'C': C_new, 'D': D_new
        }
        
        return Sample(text=X_new, latents=latents)
    
    def _render_text(self, T: np.ndarray, S: float, F: float, L: float, 
                     E: float, C: float, D: float) -> str:
        """Render text from all latent variables."""
        # Select dominant topic
        topic_idx = np.argmax(T)
        topic_name = self.topics[topic_idx]
        
        # Select subject (based on topic and D for variety)
        subject_list = self.subjects[topic_name]
        subject_idx = int(abs(D * 1000)) % len(subject_list)
        subject = subject_list[subject_idx]
        
        # Select sentiment word (binned by S)
        sent_idx = sum(S > threshold for threshold in self.sentiment_thresholds)
        sent_category = ["very_negative", "negative", "neutral", "positive", "very_positive"][sent_idx]
        sentiment_pool = self.sentiment_words[sent_category]
        sent_word = sentiment_pool[int(abs(E * 1000)) % len(sentiment_pool)]
        
        # Select formality style modifier (binned by F)
        form_idx = sum(F > threshold for threshold in self.formality_thresholds)
        form_category = ["very_casual", "casual", "neutral", "formal", "very_formal"][form_idx]
        formality_pool = self.formality_styles[form_category]
        form_modifier = formality_pool[int(abs(C * 1000)) % len(formality_pool)]
        
        # Select intensity modifier (binned by E)
        intensity_idx = min(int(E * len(self.intensity_modifiers)), len(self.intensity_modifiers) - 1)
        intensity = self.intensity_modifiers[intensity_idx]
        
        # Select detail addition (binned by D)
        detail_idx = min(int(D * len(self.detail_additions)), len(self.detail_additions) - 1)
        detail = self.detail_additions[detail_idx]
        
        # Construct sentence
        subject_cap = subject[0].upper() + subject[1:] if subject else ""
        
        # Build core sentence
        if intensity:
            core = f"{subject_cap} was {form_modifier} {intensity} {sent_word}."
        else:
            core = f"{subject_cap} was {form_modifier} {sent_word}."
        
        # Add detail if D is high enough
        if detail:
            text = f"{core} {detail}"
        else:
            text = core
        
        return text
    
    def get_causal_matrix(self) -> np.ndarray:
        """
        Get ground truth causal adjacency matrix.
        
        Order: [T, S, F, L, E, C, D]
        Returns 7x7 matrix where W[i,j] = 1 if i → j
        """
        # Variables: T(0), S(1), F(2), L(3), E(4), C(5), D(6)
        W = np.zeros((7, 7), dtype=int)
        
        # T → S, F, L (Layer 1 → Layer 2)
        W[0, 1] = 1  # T → S
        W[0, 2] = 1  # T → F
        W[0, 3] = 1  # T → L
        
        # Layer 2 → Layer 3
        W[1, 4] = 1  # S → E
        W[1, 5] = 1  # S → C
        W[2, 5] = 1  # F → C
        W[2, 6] = 1  # F → D
        W[3, 6] = 1  # L → D
        
        return W
    
    def get_causal_info(self) -> Dict:
        """Get comprehensive causal information."""
        return {
            'adjacency_matrix': self.get_causal_matrix(),
            'variable_names': ['T', 'S', 'F', 'L', 'E', 'C', 'D'],
            'graph_description': 'Wide multi-branch: T → {S,F,L} → {E,C,D} → X',
            'topological_order': ['T', 'S', 'F', 'L', 'E', 'C', 'D', 'X'],
            'layer_structure': {
                'layer_1': ['T'],
                'layer_2': ['S', 'F', 'L'],
                'layer_3': ['E', 'C', 'D'],
                'layer_4': ['X']
            }
        }
