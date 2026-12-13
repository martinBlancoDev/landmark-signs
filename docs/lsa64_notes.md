# LSA64 notes

Research date: 2026-12-13. Not legal advice.

## Pages
- Official page (author Facundo Quiroga): https://facundoq.github.io/datasets/lsa64/ (source:
  https://github.com/facundoq/facundoq.github.io/blob/master/datasets/lsa64/index.md, last changed 2022-07-09).
- Lab page (MIDUSI, III-LIDI, UNLP): https://midusi.github.io/lsa64/index.html (archived since 2019; still online).
- Paper PDF (SEDICI, UNLP repository): http://sedici.unlp.edu.ar/bitstream/handle/10915/56764/Documento_completo.pdf-PDFA.pdf
  (handle 10915/56764). arXiv copy: https://arxiv.org/abs/2310.17429 (2023-10-26, "Published in CACIC XXII").
- Contact (both pages): Facundo Quiroga, "{fquiroga}-at-lidi.info.unlp.edu.ar".

## License: the two official pages disagree

| Page | License text (verbatim) |
|---|---|
| facundoq.github.io/datasets/lsa64 (since 2020-09) | "This work is licensed under a Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International License. This basically means that: Academic, educational or personal use is allowed without restrictions. You must share any derivative works under the same license (ie, preprocessed versions of the dataset, subsets, supersets using other datasets). You must mention this website or the article LSA64: A Dataset of Argentinian Sign Language whenever you share or mention the dataset. Commercial uses of the dataset are not allowed. Please contact the authors if you are unsure about what constitutes fair use under this license, or need to use the dataset under a different license." |
| midusi.github.io/lsa64 (and the 2018 page facundoq.github.io/unlp/lsa64, Wayback 2018-06-30) | "This work is licensed under a Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International License. The dataset is made available strictly for academic purposes. No derivative works or commercial use are allowed. Please contact the authors if you are unsure about what constitutes fair use under this license, or need to use the dataset under a different license." The MIDUSI page header also says "License CC BY-NC-ND 4.0". |

CC legal code, for reference:
- BY-NC-SA 4.0, Sec. 2(a)(1)(B): "produce, reproduce, and Share Adapted Material for NonCommercial purposes only."
  (https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode.en)
- BY-NC-ND 4.0, Sec. 2(a)(1)(B): "produce and reproduce, but not Share, Adapted Material for NonCommercial purposes
  only." and "For the avoidance of doubt, You do not have permission under this Public License to Share Adapted
  Material." (https://creativecommons.org/licenses/by-nc-nd/4.0/legalcode.en)
- Both: "NonCommercial means not primarily intended for or directed towards commercial advantage or monetary compensation."

What this means for us (conservative = assume the stricter NC-ND applies):
- Training models and publishing results with citation: allowed under both.
- Publishing LSA64-derived landmarks/features: allowed under SA (same license), **not allowed under ND**. Do not publish.
- Publishing an LSA64-trained model / public non-commercial browser demo: whether model weights are "Adapted Material"
  is legally unsettled. Under SA it is fine (release the weights under CC BY-NC-SA 4.0); under ND it is unclear.
  It is still a much safer choice than an LSU-DS model (LSU-DS forbids partial transfer outright), so the brief's
  default stands, but **e-mail Facundo Quiroga** to confirm which license applies and that a non-commercial demo
  model is fine. If the demo goes public before an answer, release the weights under CC BY-NC-SA 4.0, credit LSA64,
  and keep the demo non-commercial.
- No commercial use under either license.

## Citation
- Paper title on the PDF, arXiv and the MIDUSI page: **"LSA64: An Argentinian Sign Language Dataset"**. The facundoq
  page's BibTeX uses a different title ("LSA64: A Dataset of Argentinian Sign Language") and `@Article` with
  journal = CACIC. Use the PDF title.
- Verified details: Ronchetti, Quiroga, Estrebou, Lanzarini, Rosete; XXII Congreso Argentino de Ciencias de la
  Computación (CACIC 2016); pp. 794-803 (page numbers printed in the PDF; also in the MIDUSI BibTeX, organization
  "Red de Universidades con Carreras en Informática (RedUNCI)"). Key in `paper/references.bib`: `ronchetti2016lsa64`.

## Downloads (do not download yet; sizes are those stated on the page)

| Version | Content | Stated size | Links (as labelled on facundoq.github.io) | File behind the Google Drive link |
|---|---|---|---|---|
| Raw | one video per sign repetition, ~600 KB each | 1.9 GB | Mega: https://mega.nz/#!kJBDxLSL!zamibF1KPtgQFHn3RM0L1WBuhcBUvo0N0Uec9hczK_M ; Drive: https://drive.google.com/file/d/1C7k_m2m4n5VzI4lljMoezc-uowDEgIUh/view | `lsa64_raw.zip` |
| Cut | same videos, still frames at start/end removed, ~500 KB each | 1.5 GB | Mega: https://mega.nz/#!FQJGCYba!uJKGKLW1VlpCpLCrGVu89wyQnm9b4sKquCOEAjW5zMo ; **Drive: https://drive.google.com/file/d/18VuWBAxHaSBbO7wx57kQVre78FN7GYzQ/view** | `lsa64_cut.zip` |
| Pre-processed | Matlab file with head-relative hand positions + segmented hand videos (.avi) | 800 MB | Drive: https://drive.google.com/file/d/1yhfPpI2iJzPXyx4C7MYR6IPZC3YuuYaL/view ; Mega (MIDUSI page): https://mega.nz/#!5dJjQaLQ!POWOo88zyrAwNbBNP99F-YZNcWK4g2VIz0N3_gSF4gw | `lsa64_preprocessed.zip` |

Link bugs on facundoq.github.io (checked by reading the Google Drive page titles, no download): "Cut Version - Google
Drive" points to the same file as "Raw" (`lsa64_raw.zip`), and "Preprocessed Version - Mega" actually points to the
Drive file `lsa64_cut.zip`. The midusi `sign_language_datasets` loader confirms the IDs: raw = `1C7k...`, cut =
`18Vu...`, preprocessed = `1yhf...` (https://github.com/midusi/sign_language_datasets/blob/master/sldatasets/datasethandler.py).
The Mega file names were not checked. **[VERIFY]** actual sizes after download.

**Recommended: the cut version** (`lsa64_cut.zip`, stated 1.5 GB, Drive ID `18VuWBAxHaSBbO7wx57kQVre78FN7GYzQ`). It
is smaller, removes idle frames, and is what OpenHands used (`pose_all_cut` in its configs). The pre-processed version
is not useful for us (glove-based tracking, no MediaPipe landmarks).

## File naming
- `{sign}_{subject}_{repetition}.mp4`, parsed as `sign, subject, repetition = map(int, name.split("_"))` by both the
  midusi loader (folder `all` for raw, `all_cut` for cut) and OpenHands
  (https://github.com/AI4Bharat/OpenHands/blob/main/openhands/datasets/isolated/lsa64.py).
- Zero padding to 3 digits (e.g. `001_001_001.mp4`) is widely used but not stated on the official pages. **[VERIFY]**
  after download; our `label` keys are "001".."064".
- Sign ids 1-64 map to `configs/labels_LSA64.yaml` (idx = id - 1).

## Specs (official page and paper)
- 3200 videos = 64 signs x 10 subjects x 5 repetitions. 42 one-handed, 22 two-handed signs (the H column; "B" for
  ids 29, 31, 32, 34, 35, 36, 43, 44, 45, 48, 49, 50, 51, 53, 54, 55, 56, 57, 58, 60, 61, 63).
- Camera Sony HDR-CX240 on a tripod 2 m from the wall at 1.5 m height. **1920x1080 at 60 fps.**
- Two recording sessions: first 23 one-handed signs outdoors with natural light; second 41 signs (22 two-handed,
  19 one-handed) indoors with artificial light. Which ids belong to which session is not stated. **[VERIFY]**
- **"Subject 10 from the first recordings was unavailable for the second set of recordings, and was replaced by
  another subject."** So "subject 10" is two different people across disjoint sign sets. Note this in LOSO results.
- Black clothes, white wall background, standing or sitting.
- Baseline in the paper: HMM/GMM per hand, subject-dependent random 80/20 split, 30 runs, 95.95% (sigma 0.954). Not
  signer-independent, so not comparable to LOSO. OpenHands uses a fixed signer split (train 1-8, val 9, test 10).

## Gloves and non-native signers (ecological validity)
- Page: "subjects wore fluorescent-colored gloves"; paper: "single colored gloves, with different colors for each hand".
  Gloves change hand appearance for MediaPipe (how well its hand model copes with coloured gloves was not checked),
  so **report hand-detection rates** on LSA64.
- Page: "All subjects were non-signers and right-handed, were taught how to perform the signs during the recording
  session by showing them a video of the signs as performed by one of the authors, and practiced each sign a few
  times before recording." The paper says "10 non-expert subjects".
- Consequence: LSA64 signing is imitation by hearing non-signers, with gloves and limited natural variation. Results
  and the demo model trained on it say little about recognizing native LSA (or LSU) signers. Say this in Limitations.

## Sign names
- Official list (English, with H column) on the page. Sign 08 was "Red" (duplicate of 02) until 2022-07-09 and is
  now "Pink"; the MIDUSI page still shows "Red".
- Spanish glosses: not on the official pages. OpenHands ships `lsa64_signs.es.md`, added with the commit message
  "Thanks to Facundo, Franco and team!" (https://github.com/AI4Bharat/OpenHands/commit/6aa4b8bd3a005b200727edad7b8331fe89ecee22).
  Used in `configs/labels_LSA64.yaml` as a secondary source.
- **Conflict:** the Spanish list gives 27 = Donde (where), 28 = Apellido (last name); the official English list gives
  27 = Last name, 28 = Where. One of them swaps the two signs. `gloss` is null for 027/028 until someone checks a
  video of each (or asks the authors). **[VERIFY]**
