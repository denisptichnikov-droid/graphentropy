# Adaptive Fisher forecasts and a GPT-2 linear probe

[Stories results](../../docs/Routing.md) · [GPT-2 results](../../docs/Manifold.md) · [Original setup](../integrability/README.md)

## Replay without model weights

From the repository root with Node.js 18+ and no npm dependencies, run the following commands. The first is read-only. The others regenerate the numeric outputs in this folder. Differences of a few floating-point units can depend on the JS engine.

```sh
node work/routing/test.js
node work/routing/evaluate.js
node work/routing/budget.js
node work/routing/subspace.js
node work/routing/gpt2_eval.js
```

The Stories inputs are the X, Y and P panels in work/integrability plus the training outcomes in work/propagate. A join key includes checkpoint, panel, row id and source. For GPT-2, gpt2.csv has zero-based original story ids 48 through 639. Rows are grouped by partition and token count. The first 208 training rows are sorted by story before cross-fitting. The summary head_result.json comes from a distinct probe of causal states on the same stories. Rebuilding the probe requires the actual weights.

## Dispatch

```js
const {fit, dispatch, GATE} = require("./work/routing/router");
const {training} = require("./work/routing/data");
const {potential} = require("./work/routing/kernel");
const m = fit(training("42M"));
function forecast(rows, finalProbabilities, decoderDiagonal) {
  // rows contain the 17 fields named in GATE. No evaluation targets.
  return dispatch(m, rows, i => potential(finalProbabilities[i], decoderDiagonal),
                  {fraction: 0.25});
}
```

The returned object contains predictions, scores and a boolean mask. The callback runs only for chosen indices. Use fraction for a batch cap, price for a threshold in absolute-error units, or both to leave capacity unused. With neither, the fitted training quartile is used and the call rate can drift. The diagonal is the normalized squared norm of rows of the vocabulary-centered output matrix with the final normalization gain included. The separate cheap function in kernel.js extracts the output features. See features.py in work/integrability for shared path and initial spectrum inputs.

## Full GPT-2 reproduction

Use a fresh checkout, Python 3.12 and Node.js. The first two commands below obtain third-party packages and verified public data. The Python experiment also fetches the two pinned GPT-2 files to a temporary directory. It uses approximately 550 MB of weights plus scratch space including a temporary probability array of about 154 MB. The published gpt2.csv, head_result.json and timing.json will be replaced locally. No enabled workflow is required.

```sh
export OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
python -m pip install numpy==2.3.5 safetensors==0.5.3 tokenizers==0.21.4
python -B prepare_data.py --models texts --download
python -B -u work/routing/gpt2.py
```

With a pre-existing subset and no full text file, additionally run `python -B -c "from prepare_data import WORK,TINY,asset; asset(WORK,TINY,True)"` before gpt2.py. To regenerate only the test probabilities and kernel timing against the committed measurements, add `--timing-only` to gpt2.py. Timing covers feature extraction from already computed q, method selection if applicable, and the selected estimator. The cache and all model files remain untracked.
