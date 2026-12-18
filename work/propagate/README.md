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
python -B work/propagate/split_gain.py
python -B work/propagate/diagnostics.py
python -B work/propagate/holdout.py features targets score
python -B work/propagate/mass_control.py
python -B work/propagate/verify.py
```

The two computationally expensive commands accept one or more tags (mid42, sh42, early42, mid15, mid110). The comparison script needs all five groups. Set PROBE_THREADS to limit the number of linear algebra threads. Model weights stay outside version control.

[The completed experiment](../../docs/Transformer.md) covers five settings. The files geo, response, depth, pred and split use a common window id within each setting. The codes mid42, early42, mid15 and mid110 refer to TinyStories. The code sh42 refers to transfer to Shakespeare from mid42. These rows overlap across checkpoints and depths.

## Reproduce the larger models’ analyses without weights

Run from the root with NumPy and SciPy installed. To rebuild the figure also install Matplotlib. The first command is read-only. The others regenerate the summaries, predictions and figure from the published tables.

```sh
python -B work/propagate/verify.py
python -B work/propagate/analyze.py
python -B work/propagate/diagnostics.py
python -B work/propagate/holdout.py score
python -B work/propagate/mass_control.py --score-only
python -B work/propagate/figure.py
```

The [original plan](design.md) defines the primary comparison. The diagnostics and split scripts decompose observed responses. The [follow-up](holdout_plan.md) uses 80 additional stories to evaluate clean-pass estimates. Its input features use the clean output distribution, with no perturbed forward passes at prediction time. The mass-control script is a post hoc comparison.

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
