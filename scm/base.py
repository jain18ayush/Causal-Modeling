import numpy as np
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass
from abc import ABC, abstractmethod


@dataclass
class Sample:
    """A sample from the SCM with text and latents."""
    text: str
    latents: Dict[str, np.ndarray]  # all latent variable values
    

class BaseTextSCM(ABC):
    """
    Abstract base class for text SCMs.
    Defines common interface for sampling and interventions.
    """
    
    def __init__(self, seed: Optional[int] = None):
        if seed is not None:
            np.random.seed(seed)
        self.seed = seed
    
    @abstractmethod
    def sample(self) -> Sample:
        """Draw a sample from the observational distribution."""
        pass
    
    @abstractmethod
    def intervene(self, base_sample: Sample, var_name: str, **kwargs) -> Sample:
        """Perform an intervention on a variable."""
        pass
    
    @abstractmethod
    def get_causal_matrix(self) -> np.ndarray:
        """Get the ground truth causal adjacency matrix."""
        pass
    
    @abstractmethod
    def get_causal_info(self) -> Dict:
        """Get comprehensive causal information."""
        pass
    
    @staticmethod
    def _softmax(x: np.ndarray) -> np.ndarray:
        """Numerically stable softmax."""
        exp_x = np.exp(x - np.max(x))
        return exp_x / exp_x.sum()
