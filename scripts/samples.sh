# Runs a sweep among larger sample sizes to determine which provides the best fit 
uv run intervention_experiment.py --config configs/wide_all_vars_balanced_1.json
uv run intervention_experiment.py --config configs/wide_all_vars_balanced_10.json
uv run intervention_experiment.py --config configs/wide_all_vars_balanced_50.json
uv run intervention_experiment.py --config configs/wide_all_vars_balanced_1k.json
uv run intervention_experiment.py --config configs/wide_all_vars_balanced_2k.json
