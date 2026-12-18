# Last-token perturbation experiment

[Plan fixed before scoring](design.md) · [Data and checkpoints](../../DATA.md)

Commands from the repository root with Python 3.11+, NumPy and SciPy installed.

```sh
python -B prepare_data.py --models 15M 42M 110M Shakespeare --download
python -B work/propagate/blocks.py
python -B work/propagate/geodesic.py --output work/propagate/geodesic.json
python -B work/propagate/geometry.py
python -B work/propagate/propagation.py
python -B work/propagate/analyze.py
```

The two computationally expensive commands accept one or more tags (mid42, sh42, early42, mid15, mid110). The comparison script needs all five groups. Set PROBE_THREADS to limit the number of linear algebra threads. Model weights stay outside version control.

The geodesic control and the block derivative tests passed locally. The initial local session disconnected during the larger calculation. The three scripts for full data collection and analysis are provided for reproduction. A plan or a passed derivative check by itself is not evidence that Ricci predicts amplification.
