# LSU-DS: facts from the paper and website

Research date: 2026-12-13. Sources:
- **[P]** Stassi et al., "LSU-DS: An Uruguayan Sign Language Public Dataset for Automatic Recognition", ICPRAM 2022,
  pp. 697-705, DOI 10.5220/0010894200003122. PDF: https://www.scitepress.org/Papers/2022/108942/108942.pdf
- **[W]** LSU-DS website: https://iie.fing.edu.uy/proyectos/lsu-ds/
- **[C]** Consent form: https://iie.fing.edu.uy/proyectos/lsu-ds/wp-content/uploads/sites/20/2021/10/LSU-DS_Consentimiento_Informado.pdf

No journal extension or thesis about LSU-DS was found (web search, Crossref and the Semantic Scholar API,
2026-12-13; Semantic Scholar lists 3 citing papers, none with LSU-DS results). Not exhaustive.

## Signers [P, Sec. 2]
- 10 signers, 5 female and 5 male, mean age 44.2 years (SD 13.9). 7 born deaf.
- "Nine signers have right dominant hand and 1 does not show preference for one particular hand."
- LSU acquisition: 3 before age 5, 2 between 6 and 12, "the rest after 12 years old" (so 5 late learners).
- Recorded in Montevideo, November-December 2019, indoors, controlled lighting, no gloves or markers.
- [P, Sec. 8] "Signer 3 performed LT 1 and 2 changing the dominant hand between repetitions." **Relevant for our
  no-mirroring default:** S03 contains both hand dominances.
- [P, Sec. 8] Signer 5 used a different resting position in LT1 ("hands at the sides and even behind the body").

## Cameras and video [P, Sec. 2]
- 3 FLIR "Backfly S" cameras (sic; probably Blackfly S). "camera '0', located at the center of the 3-camera array,
  triggered the other two. Cameras '1' and '2' captured the left and right sides of the signer, respectively."
  Fig. 1 shows "one frame of the frontal camera video" per signer.
  - **cam0 = centre/front**. cam1 = left side, cam2 = right side of the signer. Whether "left" means the signer's left
    or the viewer's left is not stated. **[VERIFY visually on one sequence]**
- Stereo calibration between cam0-cam1 and cam0-cam2. Calibration/projection matrices per task and signer; "The
  calibration matrices file is only available for OpenPose" (Fig. 3 caption), file name pattern
  `T1_S01_calibration_matrices.txt`.
- 1280x1024 pixels, 25 fps, mp4, H.264 (libx264), yuv420p.
- [C] The consent form (planned protocol) mentions "un conjunto de cuatro cámaras" (4 cameras); the paper reports 3.
- Segment margins: 15-20 resting frames around each letter in LT1, 25-30 frames in LT2 and LT3 [P, Sec. 8].

## Tasks [P, Sec. 4; W]
- **LT1 alphabet (T1):** "two consecutive repetitions of the complete LSU alphabet: A, B, C, D, E, F, G, H, I, J, K, L,
  LL, M, N, Ñ, O, P, Q, R, S, T, U, V, W, X, Y, Z. An exception was signer 5 who made four repetitions." (28 symbols)
- **LT2 isolated signs (T2):** "With some exceptions, three repetitions of each of 23 isolated signs were recorded for
  each signer, except for signer 10, who register four repetitions." Sec. 6: "In the LT 2, all the subjects except
  the signer 1, performed at least 3 times the complete task." Each sign appears once per task instance.
- **LT3 sentences (T3):** 7 sentences (sent_01..sent_07), "Each signer perform between 2 and 6 repetitions. Subject 6
  did not perform this task." Sec. 6: "all the signers (except signers 3 and 4) performed at least 2 repetitions".
  Variations (addition, omission, permutation, synonym, phonetic variation, substitution) are listed per signer in
  Table 3; "For ASLR purposes, the OK sentences as well as some variations (O, P, FV) can be used."
- Sentences (Table 2, sign sequence / rough translation):
  sent 01 MI PRIM@ RESPONSABLE MUY / My cousin is too responsible;
  sent 02 IMAGEN PERR@ BEBÉ LIND@ / There is a very cute puppy dog in the picture;
  sent 03 MI NIET@ GEOMETRÍA ESTUDIAR / My granddaughter/grandson studies geometry;
  sent 04 MAESTR@ LLEVAR NIÑOS RÍO / The teacher takes the children to the river;
  sent 05 ¿CÓMO-ESTÁS? ¡VAMOS ESTUDIAR GEOMETRÍA! / How are you? Let's go to study geometry!;
  sent 06 MI NIET@ MATE GUSTAR PERO IR RÍO NO / My granddaughter/grandson likes mate but he/she does not like to go to the river;
  sent 07 ÉL/ELLA MECÁNICO PERSONA GUSTAR NO / He/she does not like his/her mechanic.

## The 23 isolated signs, in order sign_01..sign_23 (found)

[P, Table 1] gives the mapping. Its caption: "1st. column: LSU-DS ID of the sign. 2nd. column: Spanish translation.
3rd column: an example of English sentence using the sign". The text says the table "includes a sign number,
hereafter used to refer to that linguistic content on the dataset". The PDF's two-column layout scrambles the table
when copied; the order below comes from the PDF content stream (`pdftotext -raw`), where every row is intact.

| ID | Spanish | English example (Table 1) | Cat. |
|---|---|---|---|
| sign 01 | Gas | Oxygen is a Gas | a |
| sign 02 | Poco | Few things | a |
| sign 03 | Permiso | Excuse me, I need to pass | a |
| sign 04 | Mate | She drinks Mate infusion | b |
| sign 05 | Nieto | My grandson is handsom | b |
| sign 06 | Perro | My dog is barking | b |
| sign 07 | Mujer | Mary is a woman | b |
| sign 08 | Rio | Nile river | b |
| sign 09 | Ambulancia | The ambulance came fast | c |
| sign 10 | Club | I do sports at the club | c |
| sign 11 | Obsesión | He has an obsession with gambling | c |
| sign 12 | Sucio | His clothes are dirty | c |
| sign 13 | Playa | Cancún beach | c |
| sign 14 | Colores | Rainbow colors | d |
| sign 15 | Campamento | The camping has many tents | d |
| sign 16 | Estudiar | I study maths | d |
| sign 17 | Primo | I play with my cousin | d |
| sign 18 | Imagen | The photo is an image | d |
| sign 19 | Enseñar | To teach a language | e |
| sign 20 | Mecánico | The mechanic repairs the car | e |
| sign 21 | Responsable | She is a responsible person | e |
| sign 22 | Teatro | The theater is an art | e |
| sign 23 | Geometría | Pythagoras tought geometry | e |

Categories [P, Sec. 4.2]: a = unimanual without movement; b = unimanual with a single movement; c = unimanual with
more than one movement; d = symmetrical bimanual; e = asymmetrical bimanual. [W] lists the same five groups with the
same signs, in the same order, **except that category c on the website reads "Ambulancia, Club, Obsesión, Olor,
Playa"** (Olor = smell) where the paper has Sucio (dirty). [P, Sec. 8]: "A particular case arises with subject 9 of
sign sucio (dirty in English). The subject changed the sign to olor (smell). This is signaled in the metadata".

Filled into `configs/labels_T2.yaml` (gloss = Table 1 Spanish, gloss_en = meaning from the English example).
Caveats:
- The mapping assumes the archive's `sign_NN` equals the paper's "sign NN". The paper says so explicitly, but
  **[VERIFY]** by watching 2-3 cam0 videos (e.g., sign_06 Perro vs sign_07 Mujer; sign_14 Colores is two-handed).
- sign_12: Sucio (paper) vs Olor (website). **[VERIFY]** with the per-register metadata files, if present in the
  archive (Fig. 3 shows `Ti_S01_r1_metadata.txt`). S09's sign_12 samples are a different sign (olor) per the paper:
  consider them label noise and report it.

## Pose data [P, Sec. 5]
- OpenPose: "body, hand, facial and foot postures (135 keypoints)", 2D per view and 3D triangulated (metres).
- MediaPipe: "The system estimates body, hand, facial and foot postures (543 keypoints) [...]. LSU-DS includes the
  following MediaPipe detections: hand, face and body outputs without any post-processing of detected landmarks. [...]
  The keypoints detected for each frame are provided in a text file associated to each video".
  - 543 = 33 pose + 468 face + 2 x 21 hands, which matches MediaPipe Holistic ("540+ keypoints (33 pose, 21 per-hand and
    468 facial landmarks)", https://research.google/blog/mediapipe-holistic-simultaneous-face-hand-and-pose-prediction-on-device/).
    So the provided landmarks are very likely **MediaPipe Holistic (legacy solution) with face mesh**. The paper names
    neither "Holistic" nor a version. **[VERIFY]** by counting rows per frame in the `.txt` files; ask the authors
    for the version.
  - The current MediaPipe Solutions guide lists a "Holistic Landmarker" task ("Combine face, hand, and body pose
    landmarks in a single pipeline", https://developers.google.com/edge/mediapipe/solutions/guide). Its availability
    in `@mediapipe/tasks-vision` for the browser is **[VERIFY]**; if available, it is the closest match to the
    LSU-DS topology.
- OpenPose vs MediaPipe agreement on LT1: mean error < 5% of trunk length for all keypoints, < 3% for hands (centroid
  subtracted); both detected all compared keypoints in 95% of frames.

## Dataset size [P, Table 4; W]
| Task | videos | json / txt files | video size | json / txt size (decompressed) | website download (OpenPose + MediaPipe) |
|---|---|---|---|---|---|
| LSU-DS-T1 | 1848 | 164.871 | 454 MB | 1.10 / 7.47 GB | 3.8 GB |
| LSU-DS-T2 | 2148 | 277.158 | 800 MB | 1.83 / 12.56 GB | 6.4 GB |
| LSU-DS-T3 | 570 | 118.185 | 385 MB | 0.79 / 5.36 GB | 2.8 GB |

("164.871" uses a thousands dot, i.e., 164,871.) Videos are 3 per sequence, so: T1 = 616 sequences, T2 = 716
sequences, T3 = 190 sequences. Folder tree [P, Fig. 3]: task / signer / subtask / repetition, files
`Ti_S01_ST1_r1_cam0.mp4`, `json/cam0/Ti_S01_ST1_r1_cam0_fr000.json`, MediaPipe `.txt` per frame, `Ti_S01_r1_metadata.txt`.
LT3 also has a gloss file per video (sign time limits, sentence limits, Spanish translation).

## Published baseline [P, Sec. 9]
- Model: VTN-PF (De Coster et al., CVPRW 2021), "We used the VTN-PF pretrained network with the standard parameters
  (sequence length = 16 and temporal stride = 2). The linear layer was redefined and fitted (learning rate = 10-3,
  early stopping with patience of 10 epochs)". Pretrained checkpoint from https://github.com/m-decoster/ChaLearn-2021-LAP
  ("Code and pre-trained models for my submission to the ChaLearn 2021 LAP challenge"); the pretraining dataset is not
  named in [P] (the ChaLearn 2021 LAP isolated-SLR challenge used AUTSL) **[VERIFY]**.
- Input: "the LT 2 front view videos and their OpenPose models" (RGB + OpenPose hand crops and pose flow).
- Protocol: "A 10-fold signer independent cross-validation procedure was performed, by splitting the data in 3 subsets
  per fold: 1 signer for testing, and the other 9 for training and validation (one validation signer was randomly
  chosen and the rest used for training)."
- Result: **93.43% top-1, 98.18% top-2, 99.58% top-5**. No standard deviation, no per-fold numbers, no seeds reported.
  The brief's number (93.43%) is correct. Only the final linear layer was trained, so this is a frozen-feature baseline.

## Related work from the same group
- **iLSU-T** (Stassi, Boria, Di Martino, Randall), IEEE FG 2025, pp. 1-10, DOI 10.1109/FG61629.2025.11099209,
  arXiv:2507.21104: "more than 185 hours" of interpreted LSU video from Uruguayan TV with audio and text, 18
  interpreters, translation baselines. Page: https://iie.fing.edu.uy/proyectos/lsu-ds/ilsu-t/ (own restricted-use
  license; the license PDF returned HTTP 403 to us). Corresponding author e-mail: astassi@cup.edu.uy.
- **LSU-446** (Manu Bervejillo Rosá, Facundo Techera, Emilio Valle Lisboa, Ariel E. Stassi, Luis Chiruzzo), WSLP 2026, pp. 111-120,
  https://aclanthology.org/2026.wslp-1.11/: 17,793 sign instances, 446 glosses from interpreted discourse; isolated
  sign baselines SPOTER vs MSG3D, best 32.7% top-1 over 446 classes (abstract). Does not mention LSU-DS on the
  landing page.
- Dutra, Aguirre, Chiruzzo, "Experiments on Automatic Alignment of Spoken Spanish and Uruguayan Sign Language
  Glosses", IEEE CHILECON 2025, DOI 10.1109/CHILECON66915.2025.11476146 (Crossref; not read).
- TReLSU-HS handshape dataset (Stassi, Delbracio, Randall, 2020), cited in [P].
- **Other published results on LSU-DS: none found.**

## Paper vs. what we observed in the archives

Observed = counts given by the orchestrator from listing the archives (not re-derived here).

| Item | Paper / website | Observed | Status |
|---|---|---|---|
| Signers | 10 | 10 (S01-S10) | match |
| T1 symbols | 28 (A-Z + LL + Ñ) | 28 | match |
| T1 repetitions | 2; signer 5 did 4 | mostly 2; S05 has 4 | match |
| T1 sequences | 1848 videos / 3 = 616 = 9x28x2 + 28x4 | (compare with index count) | check |
| T2 signs | 23, IDs "sign 01".."sign 23" with glosses | 23, `sign_01..sign_23`, no glosses in files | match (glosses now from Table 1) |
| T2 repetitions | 3; signer 10 did 4; "with some exceptions"; signer 1 did not complete 3 | mostly 3; S10 mostly 4; S01 62 instead of 69; S05/S08/S09 a few extra | consistent; S01 gap and S05/S08/S09 extras are the unspecified "exceptions" |
| T2 sequences | 2148 videos / 3 = **716** | 62 + 8x69 + S10 (about 92) + extras | **check**: the total should be 716 |
| T3 | 7 sentences, 2-6 reps, S06 absent, 570 videos = 190 sequences | not listed (assumed) | not checked |
| Cameras | 3 (cam0 centre, cam1 left, cam2 right); consent form said 4 | cam0/1/2 | match (cam1/cam2 side [VERIFY]) |
| Resolution / fps | 1280x1024, 25 fps, H.264 | (check one mp4 header) | not checked |
| Calibration | projection matrices per task and signer, OpenPose only | one calibration file per signer | match (check whether per task too) |
| Landmark files | per-frame OpenPose json + MediaPipe txt (543 keypoints) | per-frame json + txt | match (count keypoints) |
| Metadata files | `Ti_S01_r1_metadata.txt` per register | not mentioned | **check**: needed for sign_12/S09 and for variations |
| License / README | license on the website only | none in archives | consistent with the website |
| sign_12 gloss | Sucio (paper) vs Olor (website); S09 signed olor | n/a | **mismatch between sources** |
| Handedness | 9 right-dominant, 1 no preference; S03 switched hands between reps | n/a | relevant for mirroring policy |
