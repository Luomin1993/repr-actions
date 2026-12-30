# AGRP: Traffic Planning with Action Group Representations

A modern reimplementation of *Traffic Route Planning in Partially Observable Environment Using Actions Group Representation* by Minzhong Luo and Shan Yu.

The original Ubuntu/Linux Mint laptop has been lost, and the Python 2.7, Keras, and TensorFlow implementation on its hard drive is no longer available. Submission page limits also prevented the paper from documenting many implementation details. This repository rebuilds the method to make its ideas accessible, runnable, and open to further study.

The simulator, models, training pipeline, and evaluation tools were reconstructed in Python 3 and PyTorch. Architectures, rewards, and experimental settings therefore differ from the original implementation.

The reconstructed experiments are consistent with the paper's central conclusions:

- Group structure and representations provide a useful framework for capturing regularities in traffic-planning decisions.
- With sufficient training, planning and reinforcement learning based on group representations can outperform the evaluated baselines.

![Traffic environment and AGRP comparison](outputs/figure_3.png)

Requires Python 3.10+. From the repository root, create and activate a virtual environment, then run:

```bash
python -m pip install -e ".[render,gym,research,test]"

# Interactive traffic environment
python scripts/demo.py

# Short run covering training, evaluation, and figures
python scripts/reproduce.py --config configs/smoke.yaml

# Automated checks
python -m pytest -q
```

The smoke configuration checks functionality; it does not reproduce the trained comparison above. No trained models or experiment logs are bundled. New runs save their outputs under `results/`.
