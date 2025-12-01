# Runs a sweep among larger sample sizes to determine which provides the best fit 
uv run intervention_analysis.py --exp-dir experiments/wide_all_vars_balanced_1
uv run intervention_analysis.py --exp-dir experiments/wide_all_vars_balanced_10
uv run intervention_analysis.py --exp-dir experiments/wide_all_vars_balanced_50
uv run intervention_analysis.py --exp-dir experiments/wide_all_vars_balanced_1k
uv run intervention_analysis.py --exp-dir experiments/wide_all_vars_balanced_2k
