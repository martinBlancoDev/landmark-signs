# LSA64 "cut" layout (our local copy)

All numbers below were produced by `scripts/download_lsa64.py` (download, `--extract`, `--probe`) on 2026-12-13:
`C:/data/LSA64/download_info.json`, `C:/data/LSA64/video_probe.csv` (OpenCV container metadata per video) and
`logs/download_lsa64.log`. No data is in the repo.

## Download
| Item | Value |
|---|---|
| Official page | https://facundoq.github.io/datasets/lsa64/ |
| Link used | MEGA "Cut" link `https://mega.nz/#!FQJGCYba!uJKGKLW1VlpCpLCrGVu89wyQnm9b4sKquCOEAjW5zMo` (remote name `lsa64_cut.zip`) |
| Same file on Google Drive | `https://drive.google.com/file/d/18VuWBAxHaSBbO7wx57kQVre78FN7GYzQ/view` (labelled "Pre-processed / Mega" on the page; same name, size and first KiB) |
| Size | 1,504,519,604 bytes |
| SHA256 | `0bba209f3f32357233612a374d68da408c7a978e09584ddff834c0c3c96257e3` (computed by us; none is published) |
| Integrity | MEGA's embedded MAC verified during decryption; CRC32 of all 3,200 ZIP members verified before extraction |
| ZIP | 3,201 entries (folder `all_cut/` + 3,200 `.mp4`), 1,507.2 MB uncompressed, member dates 2016-05-27 to 2016-05-30 |

## Tree
```
C:/data/LSA64/
├── lsa64_cut.zip            # verified archive (kept; delete to save 1.5 GB if needed)
├── download_info.json       # URL, size, SHA256, MAC check, extraction info
├── video_probe.csv          # per-video width, height, fps, frame_count, duration_s, size_bytes, fourcc
└── raw/
    └── all_cut/
        ├── 001_001_001.mp4
        ├── 001_001_002.mp4
        ├── ...
        └── 064_010_005.mp4  # 3,200 files, no other file types
```

## Naming
`{sign:03d}_{subject:03d}_{repetition:03d}.mp4`, e.g. `020_001_004.mp4` = sign 020 ("Sweet milk"), subject 1,
repetition 4. The field order was checked on the data: the first field takes 64 values (50 files each), the second
10 values (320 files each), the third 5 values (640 files each). The sign ids match `configs/labels_LSA64.yaml`
(label "001".."064", label_idx = id - 1); our outputs are named `LSA64_S{subject:02d}_{sign:03d}_r{rep}.npz`.

## Counts
| Grouping | Count |
|---|---|
| Videos | 3,200 |
| Per subject (1-10) | 320 each (64 signs x 5 repetitions) |
| Per sign (001-064) | 50 each (10 subjects x 5 repetitions) |
| Per repetition (1-5) | 640 each |
| Per (subject, sign) | 5 each: the grid is complete, no missing or extra files |

## Video specs (all 3,200 files identical)
| Property | Value |
|---|---|
| Resolution | 1920x1080 |
| Frame rate | 59.94 fps (`r_frame_rate = 2997/50`; the page says 60 fps) |
| Codec | H.264 High profile, yuv420p, MP4 container, video only (checked with ffprobe on `001_001_001.mp4`; OpenCV reports `h264` for all) |
| Frames per clip | min 14, 5th pct 44, median 78, mean 82.8, 95th pct 140, max 201 |
| Duration | min 0.234 s, median 1.301 s, mean 1.381 s, max 3.353 s; total 1.227 h |
| File size | mean 471 KB (83 KB to 1,503 KB), 1,507.2 MB in total |
| Frames after resampling to 25 fps | min 6, median 33, mean 34.8, max 84; 111,335 in total |

Mean source frames per subject: S01 81.8, S02 89.6, S03 82.1, S04 77.5, S05 81.6, S06 93.2, S07 78.9, S08 81.0,
S09 74.9, S10 86.9. Two-handed signs are longer on average (91.7 frames) than one-handed signs (78.1).

## Anomalies and caveats
- **Very short clips.** 9 clips have fewer than 25 source frames (at most 0.40 s), all of signs 014 ("Drawer") and 015
  ("Born") by subjects 7 and 10: `014_007_005` (23 frames), `014_010_002` (16), `014_010_003` (22), `014_010_005` (16),
  `015_007_002` (14, the shortest), `015_010_002` (23), `015_010_003` (18), `015_010_004` (19), `015_010_005` (24).
  6 clips give fewer than 10 frames at 25 fps. These two signs are short for everyone (mean 57.9 and 66.2 frames for
  the other eight subjects) and S07/S10 are fast (their shortest clips of other signs have 25 and 26 frames), so this
  looks like fast signing rather than broken files; whether the "cut" segmentation trimmed part of the sign was not
  checked visually.
- **Subject 10 is two people** (official page: the original subject 10 was replaced in the second session).
- **Frame rate** is 59.94, not 60; our extractor reads it from the container.
- **Glove colours** differ per hand (magenta right, green left in the clips we inspected). With colour input the
  MediaPipe HandLandmarker rarely finds the green-gloved hand; see `docs/dataset_card_lsa64.md`.
- **Page link labels are swapped** (Drive "Cut" serves the raw zip; Drive "Pre-processed / Mega" serves the cut zip).
- Container frame counts come from OpenCV metadata; for all 20 clips of the extraction sample (and `001_001_001.mp4`,
  67 frames) the number of decoded frames matched it.
