# Shared representations on GPT-2 small

This protocol precedes scoring. The question is whether one unsupervised basis helps several classifiers with lower time to a usable model at comparable accuracy.

## Split and target

Use five public SetFit datasets at pinned revisions. SST-2 (sentiment) and AG News (topic) supply unlabeled training activations for a single frozen basis. Subjectivity, Emotion and Amazon Counterfactual English are transfer tasks. They supply no examples for the shared mapping. For each task sample 384 training, 128 development and up to 768 test texts in a deterministic random order. Development is from train. Use SST-2 dev as the held-out split and test elsewhere. Skip repeated token prefixes after truncation. No fine-tuning, map fitting, penalty selection or timing decisions on test. Report per-task accuracy and macro F1 on the natural sampled distribution.

Use 47 GPT-2 tokens at most and append EOS. GPT-2 small is frozen except for a LoRA baseline. Cache the last position residual before the final layer norm and inputs to the last MLP projection. As GPT-2 is causal and no attention follows that projection, caching is exact for LoRA restricted to that projection. Head inputs are after final layer norm. Use the same token positions, frozen features, splits and CPU settings for all methods.

## Methods

- Primary graph method G64. Center and standardize pooled source inputs, find 128 whitened principal directions, solve for the 64 smoothest orthonormal directions using the energy of an eight-neighbor graph in standardized space. The resulting linear map is frozen for all five tasks. No target graph.
- Primary references P64 (shared PCA with 64 outputs), and rank-8 LoRA with both factors learned on the final MLP projection in block 12 plus a classifier. LoRA uses Adam, cross-entropy, two learning rates, validation checkpoints and three fixed seeds. No best-seed selection. This is a narrow, cache-friendly LoRA configuration.
- Controls include the full 768-dimensional head, random projection, task-local PCA and local graph, matched PCA and graph at 32 and 128 dimensions, faster randomized PCA, a nonlinear landmark graph, a shuffled graph and Adam without the adapter. The deterministic heads use the same seven-value ridge grid and validation rule. Direct solves and gradient training optimize different objectives.
- No switching to a better method after evaluating a target. Secondary comparisons are exploratory.

## Decision rule

Compare accuracy in percentage points to both references separately. The practical noninferiority margin is 1 point, chosen for this experiment. Require the one-sided 95% lower paired bootstrap bound to be greater than −1 point on each transfer task for both references. Report the two-sided intervals and the equally weighted average. Compute paired per-example differences against mean correctness across seeds, conditional on the trained fits. Test bootstrap is not a bound on sensitivity to different training splits. A result that misses the margin is inconclusive unless it clearly establishes a loss.

Training cost includes fitting and applying the basis to train and development, task fitting, hyperparameter selection and validation. Shared construction is charged once. Report warm incremental costs separately from the combined training costs for all tasks. Include common GPT-2 extraction on train and development in total wall time. Exclude network downloads, weight loading and test scoring. Use CPU, two BLAS threads, warm-ups and repeated timed runs, medians, explicit charge for each method's hyperparameter sweep. LoRA time is per seed including both learning rates. To claim practical acceleration require at least 10% lower combined training time versus both references and noninferiority above. An overall speed advantage with extraction needs the same check including the common pass. These are engineering thresholds, not universal constants.
