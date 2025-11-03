# --- generate_text_pairs.py ---
import numpy as np
from pathlib import Path
import logging
from embed import TextSCM, generate_unique_pairs, TextEmbedder, embed_scm_pairs
from tqdm import tqdm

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

    out = Path(f"data/samples/pairs_{n_samples}.npz")

    logger.info(f"Generating {n_samples} SCM pairs...")
    scm = TextSCM(seed=42)
    pairs = generate_unique_pairs(scm, n_samples=n_samples, p_intervene_T=0.5)

    logger.info("Embedding text pairs...")
    embedder = TextEmbedder(model_name="sentence-transformers/all-MiniLM-L6-v2")
    X, Xp, interv_types, meta = embed_scm_pairs(pairs, embedder, batch_size=64)

    I = np.array([0 if t == 'T' else 1 for t in interv_types], dtype=np.int64)
    counts = np.bincount(I)

    logger.info(f"Shapes: X={X.shape}, Xp={Xp.shape}, I={I.shape}; Counts: do(T)={counts[0]}, do(S)={counts[1]}")

    np.savez(out, X=X.astype(np.float32), Xp=Xp.astype(np.float32), I=I)
    logger.info(f"Wrote {out.resolve()}")

sample_sizes = np.unique(np.round(np.logspace(1, 4, num=10)).astype(int))

for n in tqdm(sample_sizes, desc="Generating datasets"):
    generate_samples(n)