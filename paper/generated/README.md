# Generated paper inputs: contract

Everything in `paper/generated/`, `paper/tables/` and `paper/figures/` is written by

    uv run python scripts/make_report.py

from `results/*.csv` (through `landmark_signs.aggregate`). Do not edit these files by hand; rerun the script.
It runs with partial results: a missing experiment gives `\textbf{[TBD]}` values, `[TBD]` table cells and a
placeholder figure (same file name), so the paper always compiles.

## How to use in the paper

```latex
\usepackage{booktabs}            % tables
\usepackage{graphicx}            % figures
% optional, BEFORE \input: hide the "[partial]" marker of experiments that are still running
% \newcommand{\PartialMark}{}
\input{generated/numbers.tex}    % defines every \E... macro below (use \newcommand: input it once)
...
\begin{table}[t]\centering\small
  \caption{...}\label{tab:main}
  \input{tables/tab_main.tex}    % each tables/*.tex is ONLY a tabular (no table float, no caption)
\end{table}
\includegraphics[width=\columnwidth]{figures/fig_learning_curve.pdf}
```

## Value conventions

- Percentages are printed **without** the `%` sign, 1 decimal: `\EoneGRUTopOne` -> `93.4` (write `\EoneGRUTopOne\%`).
- `...Std` = standard deviation over folds (percentage points, pp); `...StdSeeds` = std over seeds of the
  fold-averaged value (pp); `...CILo` / `...CIHi` = 95% CI bounds of the mean over folds (t-distribution,
  n_folds - 1 dof), in %, clipped to [0, 100] (with few folds the t-interval can cross 100%; say so in a caption
  or footnote). `...Delta`, `...Gap`, `...Gain`, `...Minus...` = differences in pp (paired over the
  common folds), signed (e.g. `-2.3`, `+1.0`); their CIs are not clipped.
- Timing (`...InferMs`, CPU ms column of tab_main): median over runs of the per-sequence model time on the laptop
  CPU with 1 torch thread; neural models = batch-1 forward latency, baselines = batch prediction time / n.
  Measured while other experiments ran in parallel, so treat it as an upper bound.
- Fold unit: LOSO = one test signer (seeds averaged within a fold first); E2/E7 = one (test signer, draw) run.
- Missing experiment -> `\textbf{[TBD]}`. Experiment still running (fewer rows than the config expects) -> the
  value followed by `\PartialMark` (default `\textsuperscript{\textbf{[partial]}}`, defined with `\providecommand`).
- `\TBD` = `\textbf{[TBD]}`.

## Macro names

Names are letters only (digits spelled out). Pattern: `\<Prefix><Metric><Stat>`.

- **Metric**: `TopOne`, `TopFive`, `MacroFOne`.
- **Stat**: (none) = mean, `Std`, `StdSeeds`, `CILo`, `CIHi`.
- Per prefix also: `<Prefix>NFolds`, `<Prefix>NSeeds` (integers).

| Prefix | Source (results CSV, variant, condition) |
|---|---|
| `BaselineLogreg` | baseline_logreg.csv (aggregated by its own latest config_hash) |
| `BaselineDTW` | baseline_dtw.csv (same) |
| `EoneGRU`, `EoneTransformer` | e1_gru.csv, e1_transformer.csv (E1 LOSO, T2 cam0, labels as provided) |
| `EoneCleanGRU`, `EoneCleanTransformer` | e1_sensitivity_clean.csv, variants gru_clean / transformer_clean (S09 sign_12 rows dropped) |
| `Etwo<Reps>K<k>` | e2_learning_curve.csv; Reps in {`RepsAll`, `RepsOne`}; k in {`One`,`Two`,`Three`,`Five`,`Seven`,`Nine`} |
| `Ethree<Model><Cond>` | e3_robustness.csv; Model in {`GRU`,`Transformer`}; Cond = `Fps<f>Hd<h>J<j>` with f in {`TwentyFive`,`Fifteen`,`Ten`}, h in {`Zero`,`Ten`,`Thirty`,`Fifty`} (% frames per hand dropped), j in {`Zero`,`One`,`Two`} (jitter sigma, % shoulder width); or `ProvidedMatched`, `TasksClean`; alias `Clean` = `FpsTwentyFiveHdZeroJZero` |
| `Efour<Train>TestCam<c>` | e4_viewpoint.csv; Train in {`TrainCamZero`,`TrainAll`}; c in {`Zero`,`One`,`Two`} |
| `Efive<Variant><Cond>` | e5_ablations.csv; Variant in {`HandsOnly`,`HandsPose`,`HandsPoseFace`,`NoGlobalNorm`,`NoNorm`,`AlignRotation`,`MirrorAug`,`HandDropoutStrong`}; Cond in {`Clean`,`ProvidedMatched`,`TasksClean`} |
| `Esix<Model>` | e6_alphabet.csv; Model in {`GRU`,`Transformer`} (T1, 28 letters) |
| `Eseven<Init><Reps>K<k>` | e7_lsa64_pretrain.csv; Init in {`Scratch`,`Lsa`}; Reps in {`RepsAll`,`RepsOne`}; k in {`One`,`Two`,`Three`} |

### Derived macros

| Macro | Meaning |
|---|---|
| `\EoneBestModel` | text: `GRU` or `Transformer` (higher mean E1 top-1) |
| `\EoneBestTopOne`, `\EoneBestTopOneStd`, `\EoneBestTopOneCILo`, `\EoneBestTopOneCIHi`, `\EoneBestTopFive`, `\EoneBestMacroFOne` | the best E1 model's values |
| `\EoneGRUMinusTransformerTopOne` (+`CILo`,`CIHi`) | paired difference GRU - Transformer over folds (pp) |
| `\EoneBestMinusBaselineLogregTopOne`, `\EoneBestMinusBaselineDTWTopOne` (+`CILo`,`CIHi`) | best E1 model - baseline, paired over folds (pp) |
| `\EoneBestMinusPublishedTopOne` | best E1 mean top-1 - 93.43 (pp; different input, see tab_main) |
| `\<P>ParamsM`, `\<P>ParamsK` | parameters in millions (2 dec.) / thousands (integer); P in {`BaselineLogreg`,`EoneGRU`,`EoneTransformer`,`EsixGRU`,`EsixTransformer`} |
| `\<P>InferMs`, `\<P>FeatMs`, `\<P>TrainMin` | median CPU model ms per sequence, feature ms per sequence, training minutes per run; P in {`BaselineLogreg`,`BaselineDTW`,`EoneGRU`,`EoneTransformer`} |
| `\<P>Signer<s>TopOne` | per-test-signer top-1 (seed mean); s in {`One`..`Ten`}; P in {`BaselineLogreg`,`BaselineDTW`,`EoneGRU`,`EoneTransformer`,`EoneCleanGRU`,`EoneCleanTransformer`} |
| `\<P>WorstSigner`, `\<P>WorstSignerTopOne`, `\<P>BestSigner`, `\<P>BestSignerTopOne` | hardest / easiest test signer (text `S04`) and its top-1; same P as above |
| `\EoneCleanGRUDeltaTopOne`, `\EoneCleanTransformerDeltaTopOne` | clean labels - as provided, paired over folds (pp) |
| `\Etwo<Reps>KatNinety`, `\Etwo<Reps>KatEighty` | smallest k whose mean top-1 >= 90 / 80 % (text; `$>9$` if none) |
| `\EtwoKatNinety`, `\EtwoKatEighty` | aliases for `RepsAll` |
| `\EtwoNTestSigners`, `\EtwoNDraws`, `\EtwoTestSigners` | 5, 2, and the list of test signers (text) as found in the CSV |
| `\EtwoRepsAllMinusRepsOneK<k>TopOne` | reps all - reps 1 at the same k, paired (pp) |
| `\Ethree<Model>ExtractorGapTopOne` (+`CILo`,`CIHi`) | ProvidedMatched - TasksClean, paired (pp) |
| `\Efour<Train>TestCam<c>DeltaTopOne` | TestCam c - TestCamZero under the same training (pp), c in {`One`,`Two`} |
| `\Efive<Variant>CleanDeltaTopOne` | variant - `HandsPose` on clean data, paired (pp) |
| `\Efive<Variant>ExtractorGapTopOne` | ProvidedMatched - TasksClean for that variant (pp) |
| `\EsevenGain<Reps>K<k>TopOne` (+`CILo`,`CIHi`) | Lsa - Scratch, paired over (test signer, draw) (pp) |
| `\DetTTwoCam<c>NoHand`, `...OneHand`, `...TwoHands` | % frames with 0/1/2 hands detected, T2, camera c (results/lsu_detection_report.csv) |
| `\DetCorrSignerPearson`, `\DetCorrSignerPearsonP`, `\DetCorrSignerSpearman`, `\DetCorrSignerSpearmanP` | correlation over the 10 signers between best-E1 per-signer top-1 and % frames with 2 hands (T2 cam0); r with 2 decimals, p with 2 significant digits |
| `\PublishedVTNPFTopOne`, `\PublishedVTNPFTopFive` | 93.43 / 99.58: **reported** by Stassi et al. 2022 (`\cite{stassi2022lsuds}`, Sec. 9), video + OpenPose, not from our CSVs |

The complete list with one-line descriptions is the comment block at the top of `numbers.tex` (and every
`\newcommand` line carries its own `%` description).

## Tables (`paper/tables/`, tabular only, booktabs)

| File | Content |
|---|---|
| `tab_main.tex` | Baselines (LogReg, 1-NN DTW) + E1 GRU / Transformer: params, top-1 mean ± std, 95% CI, top-5, macro-F1 (mean ± std over 10 LOSO folds), CPU ms/seq; plus the VTN-PF row reported in Stassi et al. 2022 (video + OpenPose, different input; cited) |
| `tab_robustness.tex` | E3: top-1 (mean ± std) of GRU and Transformer under each single degradation (fps, hand dropout, jitter), the worst combination and the extractor shift (provided_matched vs tasks_clean) |
| `tab_viewpoint.tex` | E4: rows train cam0 / all cameras; columns test cam 0 / 1 / 2 (top-1 mean ± std) |
| `tab_ablations.tex` | E5: per variant top-1 (mean ± std), Δ vs hands+pose, macro-F1, provided_matched, tasks_clean, extractor gap |
| `tab_alphabet.tex` | E6: GRU / Transformer on the 28-letter alphabet: top-1, 95% CI, top-5, macro-F1 |
| `tab_sensitivity.tex` | E1 as provided vs clean labels (S09 sign_12 dropped): top-1 over all folds, Δ, and fold S09 alone |
| `tab_learning_curve.tex` | E2 top-1 per k (reps all / reps 1, mean [95% CI]) and E7 scratch vs LSA64-pretrained for k <= 3 |

## Figures (`paper/figures/*.pdf`, PNG copies in `docs/figures/*.png`)

| File | Content |
|---|---|
| `fig_learning_curve.pdf` | E2 top-1 vs number of training signers k (95% CI), reps all vs 1; E7 LSA64-pretrained vs scratch overlaid for k <= 3 |
| `fig_robustness.pdf` | E3 top-1 vs fps, vs hand dropout, vs jitter (one factor at a time, 95% CI), GRU and Transformer |
| `fig_confusion.pdf` | most-confused sign pairs of the best E1 model (summed over folds and seeds), labelled `gloss (gloss_en)` |
| `fig_confusion_full.pdf` | full 23x23 row-normalized confusion matrix of the best E1 model (appendix) |
| `fig_per_signer.pdf` | per-test-signer top-1: best E1 model vs LogReg and DTW baselines (mean over seeds, min-max over seeds) |
| `fig_signer_detection.pdf` | per-signer top-1 of the best E1 model vs % frames with both hands detected (T2 cam0) |

Figures are sized for one column (3.4 in wide; `fig_confusion_full` is 7 in, for `figure*` / appendix), with a
colour-blind-safe categorical palette (blue = GRU, orange = Transformer, aqua = LogReg, grey = DTW; checked for
colour-vision-deficiency separation) plus distinct markers, so identity never relies on colour alone. No video
frames and no face-mesh points (LSU-DS license). A figure of an experiment that has not run is a `[TBD]`
placeholder with the same file name; one with partial data says "[partial]" in its legend or corner.

The same functions are used by `analysis/results.ipynb` (tables as DataFrames, figures inline, qualitative notes)
and write `docs/results_summary.md`. Tests: `uv run pytest tests/test_report.py`.
