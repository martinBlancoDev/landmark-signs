# Citation verification

Checked 2026-12-13 against publisher / DOI metadata (Crossref API `api.crossref.org/works`), the arXiv API
(`export.arxiv.org/api/query`), ACL Anthology, NeurIPS proceedings, and the original PDFs where noted. DBLP was not
usable (it serves a bot-check page to automated clients). "verified" = title, authors, venue, year and pages/DOI match
the source; it does not mean the paper was read in full.

| bib key | title | source URL used to verify | status |
|---|---|---|---|
| stassi2022lsuds | LSU-DS: An Uruguayan Sign Language Public Dataset for Automatic Recognition | https://doi.org/10.5220/0010894200003122 (Crossref) + PDF https://www.scitepress.org/Papers/2022/108942/108942.pdf (pages 697-705, ISBN on p. 1) + website BibTeX https://iie.fing.edu.uy/proyectos/lsu-ds/ | verified |
| lsuds_license | The LSU Dataset Restricted Use License, Version 1.0 | https://iie.fing.edu.uy/proyectos/lsu-ds/wp-content/uploads/sites/20/2021/04/LicenciaV5English.pdf | verified (read in full) |
| stassi2025ilsut | iLSU-T: an Open Dataset for Uruguayan Sign Language Translation | https://doi.org/10.1109/FG61629.2025.11099209 (Crossref) + https://arxiv.org/abs/2507.21104 | verified |
| rosa2026lsu446 | Recognizing Uruguayan Sign Language Glosses in Continuous Discourse: A Curated Dataset and First Baselines | https://aclanthology.org/2026.wslp-1.11/ (official BibTeX) + Crossref | verified (DOI string `10.18653/2026.wslp-1.11` exactly as given by ACL Anthology and Crossref) |
| dutra2025alignment | Experiments on Automatic Alignment of Spoken Spanish and Uruguayan Sign Language Glosses | https://doi.org/10.1109/CHILECON66915.2025.11476146 (Crossref) | verified (metadata only, not read) |
| ronchetti2016lsa64 | LSA64: An Argentinian Sign Language Dataset | PDF http://sedici.unlp.edu.ar/bitstream/handle/10915/56764/Documento_completo.pdf-PDFA.pdf (pp. 794-803 printed) + https://midusi.github.io/lsa64/index.html BibTeX + https://arxiv.org/abs/2310.17429 | verified. Note: facundoq.github.io gives a different title ("A Dataset of Argentinian Sign Language"); the PDF title is used. No DOI exists. |
| uruguay2001ley17378 | Ley N° 17378 (Lengua de Señas Uruguaya) | https://www.impo.com.uy/bases/leyes/17378-2001 | verified (Art. 1 recognizes LSU "como la lengua natural de las personas sordas") |
| cinde | CINDE, Centro de Investigación y Desarrollo para la Persona Sorda | LSU-DS paper affiliation 5 and website "Participating institutions" | [VERIFY]: no official CINDE website found; needs a citable source (or cite only as acknowledgement) |
| lugaresi2019mediapipe | MediaPipe: A Framework for Building Perception Pipelines | https://arxiv.org/abs/1906.08172 (arXiv API) | verified (arXiv only; a CVPR 2019 workshop version is cited by others but not checked) |
| zhang2020mediapipehands | MediaPipe Hands: On-device Real-time Hand Tracking | https://arxiv.org/abs/2006.10214 (arXiv API; comment names CVPR 2020 CV4ARVR workshop) | verified |
| bazarevsky2020blazepose | BlazePose: On-device Real-time Body Pose tracking | https://arxiv.org/abs/2006.10204 (arXiv API; comment names CVPR 2020 CV4ARVR workshop) | verified |
| kartynnik2019facemesh | Real-time Facial Surface Geometry from Monocular Video on Mobile GPUs | https://arxiv.org/abs/1907.06724 (arXiv API) | verified |
| grishchenko2020holistic | MediaPipe Holistic: Simultaneous Face, Hand and Pose Prediction, on Device | https://research.google/blog/mediapipe-holistic-simultaneous-face-hand-and-pose-prediction-on-device/ | verified (blog post, 2020-12-10; no peer-reviewed Holistic paper found) |
| cao2021openpose | OpenPose: Realtime Multi-Person 2D Pose Estimation Using Part Affinity Fields | https://doi.org/10.1109/TPAMI.2019.2929257 (Crossref) + arXiv 1812.08008 | verified |
| decoster2021vtnpf | Isolated Sign Recognition from RGB Video using Pose Flow and Self-Attention | https://doi.org/10.1109/CVPRW53098.2021.00383 (Crossref) | verified. Pages 3436-3445 per IEEE/Crossref; the LSU-DS paper cites 3441-3450 (probably the CVF open-access numbering, not checked: CVF returned 403). |
| bohacek2022spoter | Sign Pose-based Transformer for Word-level Sign Language Recognition | https://doi.org/10.1109/WACVW54805.2022.00024 (Crossref) | verified |
| selvaraj2022openhands | OpenHands: Making Sign Language Recognition Accessible with Pose-based Pretrained Models across Languages | https://aclanthology.org/2022.acl-long.150/ (official BibTeX) + Crossref + arXiv 2110.05877 | verified |
| li2020wlasl | Word-level Deep Sign Language Recognition from Video: A New Large-scale Dataset and Methods Comparison | https://doi.org/10.1109/WACV45572.2020.9093512 (Crossref) | verified |
| sincan2020autsl | AUTSL: A Large Scale Multi-Modal Turkish Sign Language Dataset and Baseline Methods | https://doi.org/10.1109/ACCESS.2020.3028072 (Crossref) + arXiv 2008.00932 journal-ref | verified |
| jiang2021samslr | Skeleton Aware Multi-modal Sign Language Recognition | https://doi.org/10.1109/CVPRW53098.2021.00380 (Crossref) + arXiv 2103.08833 | verified |
| cho2014gru | Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation | https://doi.org/10.3115/v1/D14-1179 (Crossref) | verified |
| vaswani2017attention | Attention is All you Need | https://papers.nips.cc/paper_files/paper/2017/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html + arXiv 1706.03762 | verified (page numbers not listed on the proceedings page, so omitted) |
| szegedy2016rethinking | Rethinking the Inception Architecture for Computer Vision | https://doi.org/10.1109/CVPR.2016.308 (Crossref) | verified |
| loshchilov2019adamw | Decoupled Weight Decay Regularization | https://arxiv.org/abs/1711.05101 (arXiv comment: "Published as a conference paper at ICLR 2019") | [VERIFY]: OpenReview page (forum Bkg6RiCqY7) blocked automated access, so the forum ID was not confirmed |
| sakoe1978dtw | Dynamic programming algorithm optimization for spoken word recognition | https://doi.org/10.1109/TASSP.1978.1163055 (Crossref) | verified |
| cortes1993learningcurves | Learning Curves: Asymptotic Values and Rate of Convergence | https://papers.nips.cc/paper_files/paper/1993/file/1aa48fc4880bb0c9b8a3bf979d3b917e-Metadata.json (pages 327-334) | verified |
| hestness2017scaling | Deep Learning Scaling is Predictable, Empirically | https://arxiv.org/abs/1712.00409 (arXiv API) | verified (arXiv preprint) |
| kaplan2020scaling | Scaling Laws for Neural Language Models | https://arxiv.org/abs/2001.08361 (arXiv API) | verified (arXiv preprint) |
| viering2023learningcurves | The Shape of Learning Curves: A Review | https://doi.org/10.1109/TPAMI.2022.3220744 (Crossref) | verified |

Notes for the paper:
- Learning-curve references: Cortes et al. 1993 (power-law fit of error vs training-set size, extrapolation from small
  runs) and Viering & Loog 2023 (review) are the most relevant to "error vs number of signers". Hestness 2017 and
  Kaplan 2020 are large-scale deep-learning scaling results; cite them only as context.
- Excluded: the CEUR-WS paper "LSE-UR" (ceur-ws.org/Vol-4301/Poster4.pdf) is about Spanish Sign Language, not LSU.
- LSU-DS clause 9 requires a link to the license: cite `lsuds_license` next to `stassi2022lsuds`.

## Sprint 5 additions (paper agent, 2026-12-13)

| bib key | change | source URL used to verify | status |
|---|---|---|---|
| loshchilov2019adamw | `[VERIFY]` removed from the bib note | https://iclr.cc/virtual/2019/poster/935 (ICLR 2019 poster page: title "Decoupled Weight Decay Regularization", authors Ilya Loshchilov and Frank Hutter, link to https://openreview.net/forum?id=Bkg6RiCqY7); the OpenReview-hosted PDF is headed "Published as a conference paper at ICLR 2019". The OpenReview API itself still returns a bot challenge (HTTP 403). | verified |
| cinde | not cited in the paper; CINDE is named in the text as a participating institution of LSU-DS (`stassi2022lsuds`) | - | still [VERIFY] (no official website found) |
| (presentation only) | Internal remarks moved from `note` (printed by IEEEtran.bst) to a non-printing `comment` field in `lsuds_license`, `szegedy2016rethinking`, `loshchilov2019adamw`; arXiv ids added as `note` to `lugaresi2019mediapipe`, `zhang2020mediapipehands`, `bazarevsky2020blazepose`, `kartynnik2019facemesh`, `hestness2017scaling` (ids as already verified above); `{CVPR}` braced so the style keeps its case. No bibliographic metadata changed. | - | - |
