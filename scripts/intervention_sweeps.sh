for config in configs/types/*.json; do
  uv run intervention_experiment.py --config "$config"
done
