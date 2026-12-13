# LSU-DS license notes

Research date: 2026-12-13. Not legal advice. The archives we downloaded contain no license file, so these notes
rely on the documents published on the LSU-DS website.

## Source(s)

| Document | URL | Notes |
|---|---|---|
| LSU-DS website (English page, download form) | https://iie.fing.edu.uy/proyectos/lsu-ds/ | Links the license as "Access the Use License of the LSU-DS". To download you fill in name, e-mail, institution, department and intended use, and tick "I have read and accept the license agreement". |
| License, English PDF (linked from the page) | https://iie.fing.edu.uy/proyectos/lsu-ds/wp-content/uploads/sites/20/2021/04/LicenciaV5English.pdf | Title: "The LSU Dataset Restricted Use License Version 1.0", "Copyright (c) 2021 Universidad de la República." |
| License, Spanish PDF (in the site's media library, not linked from the page) | https://iie.fing.edu.uy/proyectos/lsu-ds/wp-content/uploads/sites/20/2021/04/LicenciaV5Espaniol.pdf | "Licencia de uso restringido del Dataset LSU (LSU-DS) Versión 1.0". Same 11 clauses. |
| Paper, Sec. 7 "License" | https://www.scitepress.org/Papers/2022/108942/108942.pdf (DOI 10.5220/0010894200003122) | Summarizes the license (quoted below). |
| Participant consent form (Spanish, scanned) | https://iie.fing.edu.uy/proyectos/lsu-ds/wp-content/uploads/sites/20/2021/10/LSU-DS_Consentimiento_Informado.pdf | Shows what the signers agreed to. |
| Ethics committee approval | https://iie.fing.edu.uy/proyectos/lsu-ds/wp-content/uploads/sites/20/2021/10/LSU-DS_Aval-Comite-Psicologia.pdf | Not read in detail. |

## Verbatim terms

Full text of the English license (extracted from the PDF; line breaks are mine):

> The LSU Dataset Restricted Use License Version 1.0
> Copyright (c) 2021 Universidad de la República.
> The Universidad de la República (UdelaR) developed the LSU-DS in compliance with the Uruguayan personal data
> protection regulations, and therefore wishes to make data available for research and educational purposes to
> qualified requestors, but only if the data are used and protected in accordance with the terms and conditions
> stated in this License.
> The data included in this dataset were collected with the prior informed consent of the participants.
> It is hereby agreed between the data requestor, hereinafter referred to as the "LICENSEE", and UdelaR, that:
> 1. The LICENSEE will not attempt to identify any individual or institution referenced in LSU Dataset restricted data.
> 2. The LICENSEE will exercise all reasonable and prudent care to avoid disclosure of the identity of any individual
>    or institution referenced in LSU Dataset restricted data in any publication or other communication.
> 3. The LICENSEE will not share access to LSU Dataset restricted data with anyone else.
> 4. The LICENSEE will not provide or transfer the LSU Dataset totally or partially to third parties.
> 5. The LICENSEE will exercise all reasonable and prudent care to maintain the physical and electronic security of
>    LSU Dataset restricted data.
> 6. The LICENSEE will use the data for the sole purpose of lawful use in scientific research and no other.
> 7. The LICENSEE agrees to contribute code associated with publications arising from this data to a repository that
>    is open to the research community.
> 8. The LICENSEE will not alter the content or the nature of the data.
> 9. The LICENSEE will cite the origin of the data in all publications and communications that use totally or
>    partially the data of the LSU Dataset. The citation must conform to the following format:… .............. and a
>    link to this License must be included.
> 10. This agreement may be terminated by either party at any time, but the LICENSEE's obligations with respect to
>     LSU Dataset data shall continue after termination.
> 11. This agreement does not imply the granting of copyright or intellectual property rights on the LSU Dataset or on
>     the data in a way other than what is established herein.
> THE DATA ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, [...]

Spanish wording of the key clauses (LicenciaV5Espaniol.pdf):
- 4: "El LICENCIATARIO no suministrará o transferirá la LSU-DS en forma total o parcial a terceros."
- 6: "El LICENCIATARIO utilizará los datos con la única finalidad de uso lícito en investigación científica y ningún otro."
- 7: "El LICENCIATARIO se compromete a aportar el código asociado a las publicaciones derivadas de estos datos a un
  repositorio abierto a la comunidad investigadora."

Paper, Sec. 7: "Data is available for research and educational purposes to qualified requesters only if the data are
used and protected in accordance with the terms and conditions stated in the LSU dataset Restricted Use License,
included in the web page." The paper also calls LSU-DS "a dynamic public domain dataset" (Sec. 1) and "openly
available to the community" (abstract). Those phrases do not override the license: access is gated by it.

Consent form, p. 3 (translated from Spanish by me): participants understood "that the recordings will eventually be
published for open use by the scientific community or whoever requests it in future studies, understanding that my
image is the medium that conveys the information of interest" ("haber comprendido que los registros recabados serán
eventualmente publicados para el uso abierto de la comunidad científica o quien lo requiera en futuros estudios,
entendiendo que mi imagen es el medio de comunicación de la información de interés"). It also says the data "serán
recogidos de manera anónima". The consent concerns publication *by the dataset authors*; licensees are still bound by
clauses 1-2 (do not identify, do not disclose identity).

## What is allowed / forbidden / unclear

| | Question | Verdict | Basis |
|---|---|---|---|
| a | Publish results / papers | **Allowed, with conditions** | Clauses 2, 7, 9 assume publications ("publications arising from this data"). Conditions: cite LSU-DS **and include a link to the license** (cl. 9); avoid disclosing signers' identity (cl. 2), so **no video frames or face images of LSU-DS signers** in the paper, README or slides (skeleton plots only; avoid plotting face-mesh points); publish the code in an open repository (cl. 7, an obligation, not an option). |
| b | Publish trained model weights | **Unclear** | Not mentioned. Weights are not "the data", but cl. 4 forbids transferring the dataset "totally or partially", cl. 6 limits use to scientific research, and cl. 11 grants no IP rights beyond the license. Whether weights count as a partial transfer is not addressed. |
| c | Publish derived landmarks / features (.npz, normalized features, re-extracted MediaPipe) | **Forbidden (conservative reading)** | The provided OpenPose/MediaPipe outputs are part of the dataset, so sharing them, even converted, is a partial transfer (cl. 3, 4). Landmarks we re-extract from the LSU-DS videos are derived from restricted data; treat them the same way. |
| d | Public demo (e.g., browser demo running an LSU-DS-trained model) | **Unclear, leaning no without permission** | A browser demo ships the model file to every visitor, so it reduces to (b). A public demo for anyone is also hard to frame as "the sole purpose of lawful use in scientific research" (cl. 6). A local demo on the user's laptop, and a GIF of the user (not an LSU-DS signer) using it, are research communications and low risk, but must cite LSU-DS and link the license (cl. 9). |
| e | Redistribution of the data (any part) | **Forbidden** | Cl. 3 (no sharing access), cl. 4 (no transfer, total or partial), cl. 5 (keep it secure). Also: do not put LSU-DS files on OneDrive/shared drives or in CI artifacts. |
| f | Citation / acknowledgement | **Required** | Cl. 9: cite "in all publications and communications" plus "a link to this License". The citation format in the license is left blank ("….............."); the website asks for the BibTeX entry `stassi2022lsu` (ICPRAM 2022, pp. 697-705), see `paper/references.bib` key `stassi2022lsuds`. |
| g | Commercial use | **Forbidden** | Cl. 6: "sole purpose of lawful use in scientific research and no other". (The preamble also mentions "educational purposes"; clause 6 does not.) |

Other points to note:
- Cl. 8 "will not alter the content or the nature of the data" is ambiguous. Normal preprocessing for research (normalization,
  resampling) is surely intended to be fine, but this is not stated. It reinforces: never publish modified copies.
- Cl. 10: obligations survive termination, so delete local copies only in a way that keeps them secure, and do not
  publish data later.
- The license is a contract between "the data requestor" and UdelaR. Collaborators need their own access (cl. 3).
  Note this for any co-author or mentor who wants to rerun the experiments.

## Recommendation for this project

1. **Paper/README:** publishing results is fine. Cite LSU-DS (BibTeX from the website) **and add the license URL**
   (https://iie.fing.edu.uy/proyectos/lsu-ds/wp-content/uploads/sites/20/2021/04/LicenciaV5English.pdf) in the
   dataset section and in the README. Use skeleton/landmark visualizations only; no LSU-DS video frames or faces.
   Make the code repository public (cl. 7 requires it).
2. **Data:** never commit or upload LSU-DS files, converted `.npz`, features, or per-sequence predictions that embed
   landmarks. Aggregate numbers (accuracy, confusion matrices, detection rates) are fine.
3. **Models:** keep LSU-DS-trained checkpoints **private** (local only, outside the repo).
4. **Demo:** follow the brief's conservative default. The **public browser demo uses the LSA64-trained model** (but see
   the LSA64 license conflict in `docs/lsa64_notes.md`). The LSU-DS model is used only in the local webcam demo; a
   README GIF of the user signing with it is acceptable if the README cites LSU-DS and links the license.
5. Ask the dataset authors (below). If they give written permission to publish weights or a demo, keep the e-mail and
   cite it in the README.

## Questions for the user / the dataset authors

For the user:
- Did the download form or the e-mail you received show any extra terms beyond LicenciaV5? Did you state an
  "intended use" that covers a demo? (The form records it.)
- Does any co-author need data access? Each person must request it (cl. 3).

Suggested e-mail to the authors. Contact: the iLSU-T paper lists the corresponding author Ariel E. Stassi,
astassi@cup.edu.uy (https://arxiv.org/html/2507.21104v1). The LSU-DS paper and website give no contact e-mail;
Gregory Randall (Instituto de Ingeniería Eléctrica, Facultad de Ingeniería, UdelaR) is the last author. The consent
form lists the experiment leads Roberto Aguirre (raguirre@psico.edu.uy) and Alejandro Fojo. Ask:
1. May we publish weights of a small landmark-only classifier (< 1M parameters) trained on LSU-DS T2, for non-commercial
   research use? It cannot reconstruct videos or identities.
2. May a public, non-commercial browser demo run that model (webcam processed on the user's device, nothing uploaded)?
3. Which citation format should fill the blank in clause 9, and is the license PDF URL above the link to include?
4. For sign_12: is the gloss "Sucio" (paper, Table 1) or "Olor" (website)? (See `docs/lsu_paper_facts.md`.)
5. Which MediaPipe version produced the provided `.txt` landmarks?
