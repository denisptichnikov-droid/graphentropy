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

## Supplementary experiment on Stories260K

This independent implementation runs on Node.js 18+ without any npm dependencies. It is an additional experiment. The model and tokenizer are smaller, the injection is after block 2 of 5, and the control uses central differences throughout, including the first-block response. It omits the translated-center test. The validation command below fetches and verifies data in the same project layout as the larger experiments.

```sh
python -B prepare_data.py --models 260K Shakespeare --download
node work/propagate/control260.js
```

The two panels share a fixed model, a single draw of eight transverse directions per window and two radii. The input coefficient for the first step is measured from the unmodified next state, so even the basic forecast needs this one unperturbed transition. Neither the final state nor its perturbed versions enter the basic forecast. The upper bound on the Gram vs QR discrepancy is checked for every volume.

[Geodesic derivation and a counterexample](../../docs/Propagation_Theory.md)

## Recheck without any model download

From the repository root, run `node work/propagate/control260.js --check-results` to fit the regressions and recalculate the ranks, paired intervals and matched comparison from the published CSV files. This checks the statistical summaries. The full command above additionally reconstructs the forward passes, validates the older Python reference and overwrites the generated CSV and JSON files.

The paired follow-up keeps the 64 even TinyStories IDs and the same random draws before projection. It drops the final period, which changes the identity and position of the final token. It was added after examining the first results. See the [Russian report](../../docs/Propagation.md).
