# Follow-up on a single clean pass

This is a secondary analysis motivated by the results for 128 Stories42M windows in the initial experiment. The main test of Ricci is unchanged. Before computing new intervention outcomes, set aside the last 80 TinyStories windows (176–255). Those rows are new to this perturbation study, not necessarily to all previous research in this repository. Use every window with the same alternating period rule, the same checkpoint, injection after block 4, and the same direction generator and finite-difference target as mid42.

The hypothesis is that keeping the initial logit derivatives fixed while updating only the class probabilities to the unperturbed output improves estimates of transverse response beyond simple statistics from the same clean pass. This uses all clean blocks and cannot serve as an early warning before inference. No downstream derivatives or perturbed output are available to these estimators.

Train once on mid42 with the published ridge procedure. Compare

- The original baseline (initial spectrum, probability summaries, step and norms).
- A stronger baseline adding clean final entropy, peak probability, log collision probability and log ratio of final to initial residual norms.
- That stronger baseline plus the frozen logit-derivative estimate, evaluated with the same eight initial directions.
- As a direction control, use the same estimate from an independently drawn transverse bundle at the same context and the same longitudinal vector. Also report the direct estimate and the estimate with only the original baseline as calibration.

Primary follow-up measure is the percentage MAE reduction for model three against model two on all 80 windows, with 10,000 paired bootstrap resamples at fixed predictions. Also report even and odd strata. No tuning on the 80 outcomes. The unrelated Shakespeare transfer from the original protocol is a secondary comparison. Results of the original Ricci analysis, of the post hoc decomposition and of this follow-up must be labeled separately.
