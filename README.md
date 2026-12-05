# Predicting Routing-Congestion Hotspots on Unseen Chip Designs

Code for the CS230 (Autumn 2026) final project by Abdalazeez Jerby.

```
data/      download.sh, build_all.sh, preprocess.py (CircuitNet-N14 maps and hotspot labels), splits/
src/       data.py, models.py, train.py, evaluate.py, metrics.py, eda.py, report.py, figures.py
scripts/   experiments.sh (Phase 1), phase2.sh (Phase 2 search and follow-ups), smoke_test.sh
tests/     metric tests against scikit-learn
```

Python dependencies are in `requirements.txt`. Data: [CircuitNet-N14](https://huggingface.co/datasets/CircuitNet/CircuitNet) (BSD 3-Clause).
GPDL model code, the N14 split lists and the NRMSE/SSIM definitions are adapted from the
[CircuitNet reference implementation](https://github.com/circuitnet/CircuitNet) (BSD 3-Clause).
