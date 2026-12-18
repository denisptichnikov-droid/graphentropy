# Fisher volume forecasts and block order

[Results and derivation in Russian](../../docs/Integrability.md) · [First design](plan.md) · [Transfer follow-up](transfer_plan.md) · [Data](../../DATA.md)

## Reproduce from committed tables

Use Python 3.11 or newer. The tested environment used Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0, matplotlib and threadpoolctl. Run from the repository root. No weights or network access are needed for these checks.

```sh
python -B work/integrability/checks.py
python -B work/integrability/correlated.py
python -B work/integrability/verify.py
python -B work/integrability/score.py
python -B work/integrability/transfer.py score
python -B work/integrability/sensitivity.py
python -B work/integrability/figure.py
```

Files X contain predictors and separate order diagnostics, P contains predictions, and Y contains central differences and Jacobian controls. K adds the potential with a 64-row Gram block for earlier panels. Always join on model, panel, id and source. An id is local to the panel. Sources are one-based complete story numbers or zero-based Unicode offsets in Tiny Shakespeare. The same text can occur across checkpoints. The extra panel uses a separate seed offset.

The training labels come from the earlier response_mid files in [propagate](../propagate) plus clean_outcomes for 42M. Each model is trained separately. The older 80 examples are now training data. See [fit.py](fit.py) for all specifications. The primary method uses only the weighted scalar offset and six clean features. The plus variants use additional block evaluations or derivatives. The second experiment uses 16 previous play labels per model to shift each prediction by a constant.

## Rebuild with local checkpoints

Follow [the data instructions](../../DATA.md) for the hash-pinned assets. The full TinyStories validation file is needed in addition to the 256-story subset. The second command also handles old installations with only the subset. Weight and text files stay outside version control.

```sh
export OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2
python -B prepare_data.py --models 15M 42M 110M Shakespeare --download
python -B -c "from prepare_data import WORK,TINY,asset; asset(WORK,TINY,True)"
python -B work/integrability/windows.py
python -B work/integrability/transfer_windows.py
python -B work/integrability/features.py
python -B work/integrability/fit.py
python -B work/integrability/truth.py
python -B work/integrability/score.py
python -B work/integrability/transfer.py trace
python -B work/integrability/transfer.py fit
python -B work/integrability/transfer.py measure
python -B work/integrability/transfer.py score
python -B work/integrability/sensitivity.py
python -B work/integrability/verify.py
python -B work/integrability/figure.py
python -B work/integrability/timing.py
```

These commands regenerate the outputs in place. Compare to the original commits to audit a rerun. Rounding can vary across BLAS implementations and the ExtraTrees baseline can vary with the library version. Timing is hardware dependent. Run the benchmark alone, with the CPU idle. It excludes the clean trace, construction of the probes, the endpoint probabilities, the diagonal preprocessing and model fitting. The batch of eight includes nine response directions per example.
