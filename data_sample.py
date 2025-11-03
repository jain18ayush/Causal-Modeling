# --- run_experiments.py ---
import numpy as np
from pathlib import Path
import logging
from tqdm import tqdm

from generate_text_pairs import generate_samples
from predict_scm import train

# Configure logging
log_file = Path("run_experiments.log")
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_file, mode='a'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def check_exists(n_samples):
    """Check if both data and results exist for this sample size."""
    data_path = Path(f"data/samples/pairs_{n_samples}.npz")
    result_path = Path(f"learned_weight_matrix_{n_samples}.npy")
    return data_path.exists(), result_path.exists()


def main():
    # Define sample sizes
    sample_sizes = np.unique(np.round(np.logspace(1, 4, num=100)).astype(int))
    
    logger.info(f"Sample sizes to process: {sample_sizes.tolist()}")
    
    # Check which experiments are already complete
    to_run = []
    for n in sample_sizes:
        data_exists, result_exists = check_exists(n)
        if result_exists:
            logger.info(f"✓ n={n:5d}: Already complete (skipping)")
        elif data_exists:
            logger.info(f"→ n={n:5d}: Data exists, needs training")
            to_run.append((n, False))  # (size, needs_data_generation)
        else:
            logger.info(f"○ n={n:5d}: Needs data generation and training")
            to_run.append((n, True))
    
    if not to_run:
        logger.info("All experiments already complete!")
        return
    
    logger.info(f"\nWill process {len(to_run)} experiment(s)")
    
    # Run experiments
    for n, needs_data in tqdm(to_run, desc="Running experiments"):
        logger.info(f"\n{'='*60}")
        logger.info(f"Processing n={n} samples")
        logger.info('='*60)
        
        try:
            # Step 1: Generate data if needed
            if needs_data:
                logger.info(f"[1/2] Generating data for n={n}...")
                generate_samples(n_samples=n)
            else:
                logger.info(f"[1/2] Data already exists for n={n}, skipping generation")
            
            # Step 2: Train and evaluate
            logger.info(f"[2/2] Training ILCM and learning DAG for n={n}...")
            train(data_size=n)
            
            logger.info(f"✓ Completed n={n}")
            
        except Exception as e:
            logger.error(f"✗ Failed for n={n}: {e}", exc_info=True)
            continue
    
    logger.info("\n" + "="*60)
    logger.info("Experiment suite complete!")
    logger.info("="*60)


if __name__ == "__main__":
    main()