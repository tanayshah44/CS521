# HW5 Bonus 1: where does bias in a small LLM come from?

Model: Llama-3.2-1B (falls back to Qwen2.5-1.5B if the first model cannot be loaded). Prompts: BOLD (Dhamala et al., 2021).

Files
- `bias_experiment.py`: the experiment (measure bias, read a sentiment direction, attribute it to components, edit the model).
- `model_edit.py`: the model-editing code (forward hooks for activation addition, directional ablation and subspace erasure; activation capture; likelihood).
- `configs/main.yaml`: settings of the reported run. `configs/quick.yaml`: tiny settings for a smoke test.
- `hw5_bonus1_bias_directions.ipynb`: Colab notebook that writes these files, runs the experiment and shows the outputs.

Run
```
git clone https://github.com/amazon-science/bold.git
pip install vaderSentiment pyyaml transformers accelerate scikit-learn scipy matplotlib
python bias_experiment.py --config configs/main.yaml
```
Outputs (figures, `results.json`, `edit_examples.json`) go to `outputs_bonus1/`.
