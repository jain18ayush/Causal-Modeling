# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a causal inference research project that learns causal graph structures from text data using neural network models. The core approach:

1. **Structural Causal Models (SCMs)** generate synthetic text with known causal structure
2. **Text embeddings** transform text into continuous representations
3. **ILCM (Interventional Latent Causal Models)** learns the causal graph from paired observations and interventions
4. **NOTEARS-based structure learning** recovers the ground truth DAG from latent variables

The project implements the framework from "Weakly supervised causal representation learning" adapted for text data.

## Core Architecture

### SCM Layer (`scm/`)

Structural Causal Models define ground-truth causal relationships between latent variables and text generation:

- `scm/base.py` - Abstract base class for all SCMs
- `scm/SimpleSCM.py` - Basic 2-variable model (Topic → Sentiment → Text)
- `scm/WideSCM.py` - Complex multi-branch model with 7 latent variables:
  - **Layer 1**: T (topic simplex)
  - **Layer 2**: S (sentiment), F (formality), L (length preference)
  - **Layer 3**: E (emotion intensity), C (complexity), D (detail level)
  - **Output**: X (rendered text)

The causal graph structure is: `T → {S, F, L} → {E, C, D} → X`

Key methods:
- `sample()` - Generate a single observation with latent variables
- `intervene(var_name, value)` - Perform hard interventions (do-calculus)
- `_render_text()` - Deterministic mapping from latents to text

### Data Pipeline

1. **Generation** (`generate_text_pairs.py`):
   - Creates (X, X') pairs where X' is an intervention on X
   - Interventions target specific latent variables (e.g., do(S), do(T))
   - Uses `embed.generate_unique_pairs()` to ensure diversity

2. **Embedding** (`embed.py`):
   - `TextEmbedder` - Wraps sentence-transformers models
   - Default: `sentence-transformers/all-MiniLM-L6-v2`
   - Converts text pairs to continuous embeddings for neural training
   - `embed_scm_pairs()` - Batch processing with metadata tracking

3. **Storage**:
   - Data saved to `data/samples/WideSCM/pairs_{n_samples}.npz`
   - Format: `{X_emb, X_tilde_emb, intervention_types, metadata}`

### Neural Architecture (`circuit/`)

Implements the ILCM (Interventional Latent Causal Model):

- `circuit/model.py` - Core ILCM components:
  - `NoiseEncoder` - q(e|x): Variational encoder mapping embeddings → latent noise
  - `DataDecoder` - p(x|e): Reconstructs embeddings from latents
  - `InterventionEncoder` - q(I|x,x'): Predicts which variable was intervened
  - `SolutionFunctions` - Conditional 1D affine flows implementing structural equations
  - `ILCM` - Full model combining all components

- `circuit/train.py` - Training loop with ELBO loss
- `circuit/dataset.py` - PyTorch Dataset wrapper for intervention pairs
- `circuit/enco.py` - Latent extraction and DAG structure learning:
  - `extract_latents()` - Encode data to latent space z
  - `learn_dag_interventional()` - NOTEARS algorithm for graph recovery
  - `threshold_graph()` - Convert continuous weights to binary adjacency matrix

### Experiment Framework

- `intervention_experiment.py` - Main experimental pipeline:
  - `ExperimentConfig` - Centralized configuration dataclass
  - `run_experiment()` - End-to-end: generate → embed → train → evaluate
  - Supports both uniform and per-variable intervention schedules

- `config_generator.py` - Programmatic config generation for ablation studies:
  - Prefix experiments (1-7 variables)
  - Leave-one-out experiments
  - Sample size scaling experiments

- `configs/` - JSON configuration files defining experimental conditions

## Key Concepts

### NOTEARS Algorithm

The learned weight matrix W from structure learning:
- Each W[i,j] is a **regression coefficient**, not a probability
- Sign is meaningless; only magnitude |W[i,j]| indicates edge strength
- Enforces acyclicity via differentiable constraint h(W) = tr(e^W) - d = 0
- Sparsity induced by L1 penalty
- See `docs/NOTEARS.md` for details

### Intervention Masks

The `I_mask` tensor is crucial for structure learning:
- Shape: [N, d_vars]
- One-hot encoding indicating which variable was intervened
- Used to exclude intervened variables from regression (breaks edges to them)
- Pre-intervention samples get all-zero mask

### Graph Recovery Metrics

Standard causal discovery metrics (see `intervention_analysis.py`):
- **SHD** (Structural Hamming Distance) - edit distance to ground truth
- **Precision/Recall/F1** - edge-level classification metrics
- **AUROC/AUPRC** - threshold-free evaluation of edge weights

## Development Commands

### Generate Data

```bash
# Generate intervention pairs at multiple sample sizes
python generate_text_pairs.py

# Or use config-based generation (more control)
python intervention_experiment.py --config configs/samples/wide_all_vars_balanced_1k.json
```

### Run Experiments

```bash
# Single experiment from config
python intervention_experiment.py --config configs/samples/wide_all_vars_balanced_1k.json

# Generate configs for ablation study
python config_generator.py
```

### Analyze Results

```bash
# Compute graph recovery metrics
python intervention_analysis.py

# Aggregate metrics across runs
python general_analysis.py

# Visualize weight matrices
python plot_weight_matrix.py
```

### Working with Models

```bash
# Train ILCM directly (lower-level API)
python predict_scm.py  # trains on pre-generated data

# Or use the experiment framework (recommended)
```

## Important Files

### Documentation (`docs/`)

- `docs/scm.md` - Mathematical specification of the SCM (structural equations, distributions)
- `docs/explanation.md` - Detailed walkthrough of `_render_text()` function
- `docs/NOTEARS.md` - Explanation of weight matrix interpretation
- `docs/experiment(2-5).md` - Historical experiment notes

### Analysis Outputs (`graphs/`)

- `graphs/aggregated_metrics.csv` - Summary statistics across runs
- `graphs/runs_raw.csv` - Per-experiment raw metrics
- Various `.png` files - Visualizations of convergence and performance

### Experiment Outputs (`experiments/`)

Each experiment creates a subdirectory with:
- `config.json` - Full configuration snapshot
- `var_names.json`, `var_to_idx.json` - Variable name mappings
- `learned_W.npy` - Learned weight matrix
- `graph_recovery_metrics.json` - Computed metrics
- `pairs_preview.json` - Sample of generated text pairs (debugging)

## Dependencies

Python 3.11+ recommended. Uses `.venv` for isolation.

Key packages:
- `torch` - Neural network training
- `sentence-transformers` - Text embeddings
- `numpy` - Numerical computing
- `scikit-learn` - Evaluation metrics

Install: The project uses a virtual environment at `.venv/` (already set up).

## Architecture Notes

### Why the Two-Stage Pipeline?

1. **SCM → Text pairs**: Controlled ground truth for validation
2. **Text → Embeddings**: Bridge symbolic and continuous domains
3. **Embeddings → Latents**: Learn identifiable causal representations
4. **Latents → Graph**: Structure learning with interventional data

This design allows independent validation of each stage.

### Identifiability

The model relies on:
- **Hard interventions**: Break incoming edges to intervened variables
- **Sufficient diversity**: Each variable must be intervened independently
- **Perfect interventions**: Intervention targets are known (strong supervision)

Weak identifiability conditions are satisfied by the experimental design.

### File Naming Conventions

- `*_experiment.py` - Full experimental pipelines
- `*_analysis.py` - Post-hoc metric computation
- `embed.py` - Embedding utilities (despite singular name, not just one function)
- `circuit/` - "Circuit" refers to the causal computation graph

## Common Tasks

### Adding a New SCM

1. Subclass `BaseTextSCM` in `scm/`
2. Implement `_sample_latents()` and `_render_text()`
3. Define causal weights and adjacency matrix
4. Update `embed.generate_unique_pairs()` if new intervention types needed

### Running an Ablation

1. Use `config_generator.py` to create configs
2. Run experiments: `for cfg in configs/*.json; do python intervention_experiment.py --config $cfg; done`
3. Aggregate results: `python general_analysis.py`

### Debugging Bad Graph Recovery

Check in order:
1. Text pair quality (`pairs_preview.json`)
2. Embedding alignment (PCA of `X_emb` vs `X_tilde_emb`)
3. ILCM reconstruction loss (should be < 1.0)
4. Intervention encoder accuracy (check logits)
5. NOTEARS convergence (h(W) should be ~0)
6. Threshold τ (try visualizing full weight matrix first)

## Known Issues

- The `repos/` directory contains external reference code (not part of main pipeline)
- Some notebooks in root directory are exploratory (not production code)
- Deleted files visible in git status are archived experiments
