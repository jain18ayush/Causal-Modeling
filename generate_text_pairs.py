# --- generate_text_pairs.py ---
import numpy as np
from pathlib import Path
import logging
from embed import generate_unique_pairs, TextEmbedder, embed_scm_pairs
from tqdm import tqdm
from scm import SimpleSCM, WideSCM

# Configure logging to both console and file
log_file = Path("generate_text_pairs.log")
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file, mode='a'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def generate_samples(n_samples=5000): 

    out = Path(f"data/samples/WideSCM/pairs_{n_samples}.npz")

    logger.info(f"Generating {n_samples} SCM pairs...")
    scm = WideSCM(seed=42)
    pairs = generate_unique_pairs(scm, n_samples=n_samples)

    logger.info("Embedding text pairs...")
    embedder = TextEmbedder(model_name="sentence-transformers/all-MiniLM-L6-v2")
    X_emb, X_tilde_emb, intervention_types, metadata = embed_scm_pairs(pairs, embedder, batch_size=32)

    np.savez(out, X_emb=X_emb, X_tilde_emb=X_tilde_emb, intervention_types=intervention_types, metadata=metadata)
    logger.info(f"Wrote {out.resolve()}")

sample_sizes = np.unique(np.round(np.logspace(1, 4, num=4)).astype(int))

for n in tqdm(sample_sizes, desc="Generating datasets"):
    generate_samples(n)