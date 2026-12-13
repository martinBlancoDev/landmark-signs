# LSU-DS detection report (provided MediaPipe landmarks)

How often do the landmarks shipped with LSU-DS contain a pose, a face and 0, 1 or 2 hands per frame? Computed over
all 3,996 converted sequences (442,029 frames) by `scripts/lsu_detection_report.py` (run 2026-12-13T17:02:51, git
`d9402b0`). Aggregates: `results/lsu_detection_report.csv` (221 rows: per task x camera, per signer x camera, per
label x camera). All tables, also per camera 1 and 2 and per label: `logs/lsu_detection_tables.md` (generated).
Rates are pooled over frames (frames with the property / all frames of the group), in %.

"impl." = frames whose provided hand is detected but flagged implausible by the simple rule in
`lsu_loader.implausible_hands` (palm shorter than 0.10 shoulder widths, or wrist more than 0.25 shoulder widths from
the pose wrist of that side). Those hands are counted as detected in the 0/1/2 columns, as the files say; the flag
shows how many of them are probably degenerate (see `docs/lsu_tasks_vs_provided.md`).

![Hands per frame by task and camera](figures/lsu_detection_hands_by_camera.png)

## Per task and camera

| task | camera | frames | 0 hands | 1 hand | 2 hands | pose | face | left | right | left impl. | right impl. |
|---|---|---|---|---|---|---|---|---|---|---|---|
| T2 | all | 277,158 | 0.2 | 18.1 | 81.7 | 100.0 | 99.9 | 87.4 | 94.0 | 10.6 | 11.6 |
| T2 | cam0 | 92,386 | 0.2 | 14.5 | 85.3 | 100.0 | 100.0 | 88.9 | 96.2 | 11.7 | 11.4 |
| T2 | cam1 | 92,386 | 0.2 | 17.8 | 82.0 | 100.0 | 99.9 | 86.8 | 95.0 | 10.4 | 11.7 |
| T2 | cam2 | 92,386 | 0.3 | 22.0 | 77.7 | 100.0 | 99.7 | 86.5 | 90.9 | 9.7 | 11.8 |
| T1 | all | 164,871 | 0.6 | 10.7 | 88.6 | 100.0 | 99.7 | 93.3 | 94.8 | 7.6 | 7.1 |
| T1 | cam0 | 54,957 | 0.1 | 9.9 | 90.0 | 100.0 | 100.0 | 93.5 | 96.3 | 7.0 | 6.6 |
| T1 | cam1 | 54,957 | 0.1 | 12.5 | 87.3 | 100.0 | 100.0 | 92.5 | 94.7 | 6.3 | 7.4 |
| T1 | cam2 | 54,957 | 1.6 | 9.8 | 88.6 | 100.0 | 99.2 | 93.7 | 93.3 | 9.4 | 7.4 |

The pose is missing in 1 frame of 442,029, the face in 819 frames (mostly camera 2). Frames without any hand are rare
(0.1-1.6%): Holistic almost always reports at least one hand, because it looks for each hand around the pose wrist.

## Per signer, camera 0

![Hands per frame by signer, camera 0](figures/lsu_detection_hands_by_signer.png)

T2 (isolated signs):

| signer | frames | 0 hands | 1 hand | 2 hands | left | right | left impl. | right impl. |
|---|---|---|---|---|---|---|---|---|
| S01 | 8,939 | 0.1 | 15.1 | 84.8 | 98.5 | 86.2 | 1.9 | 28.1 |
| S02 | 9,472 | 0.0 | 2.9 | 97.1 | 98.9 | 98.1 | 4.1 | 16.2 |
| S03 | 9,583 | 0.1 | 2.8 | 97.1 | 98.6 | 98.4 | 2.6 | 16.1 |
| S04 | 8,857 | 0.1 | 4.7 | 95.2 | 99.1 | 96.0 | 0.8 | 34.9 |
| S05 | 9,826 | 0.3 | 5.2 | 94.5 | 97.0 | 97.3 | 1.6 | 2.6 |
| S06 | 7,760 | 0.5 | 63.6 | 35.9 | 38.6 | 96.9 | 3.6 | 1.5 |
| S07 | 9,191 | 0.1 | 8.5 | 91.4 | 92.6 | 98.7 | 42.5 | 2.0 |
| S08 | 9,251 | 0.1 | 5.3 | 94.6 | 99.3 | 95.3 | 0.9 | 8.5 |
| S09 | 9,139 | 0.0 | 8.1 | 91.8 | 94.2 | 97.6 | 23.4 | 4.7 |
| S10 | 10,368 | 0.8 | 34.7 | 64.5 | 66.9 | 96.9 | 32.5 | 0.8 |

T1 (alphabet):

| signer | frames | 0 hands | 1 hand | 2 hands | left | right | left impl. | right impl. |
|---|---|---|---|---|---|---|---|---|
| S01 | 4,920 | 0.0 | 15.9 | 84.1 | 99.4 | 84.7 | 2.6 | 27.3 |
| S02 | 4,801 | 0.0 | 1.3 | 98.7 | 100.0 | 98.7 | 0.0 | 1.2 |
| S03 | 5,151 | 0.4 | 6.1 | 93.5 | 94.5 | 98.6 | 11.7 | 24.8 |
| S04 | 5,386 | 0.0 | 1.2 | 98.8 | 100.0 | 98.8 | 0.0 | 1.8 |
| S05 | 8,926 | 0.5 | 3.1 | 96.4 | 99.4 | 96.6 | 0.0 | 2.7 |
| S06 | 4,551 | 0.0 | 4.7 | 95.3 | 99.6 | 95.6 | 0.0 | 1.2 |
| S07 | 5,119 | 0.0 | 17.7 | 82.3 | 83.5 | 98.8 | 35.6 | 1.0 |
| S08 | 6,024 | 0.0 | 5.1 | 94.9 | 99.9 | 95.1 | 0.3 | 5.4 |
| S09 | 4,953 | 0.0 | 8.0 | 92.0 | 93.2 | 98.8 | 25.4 | 2.9 |
| S10 | 5,126 | 0.1 | 41.2 | 58.7 | 61.4 | 97.2 | 0.5 | 1.1 |

## Per sign / letter

Differences between labels are much smaller than between signers. Camera 0: T2 signs have 79.9% (sign_21) to 89.4%
of frames with two hands, at most 0.7% with none (sign_16); T1 letters 82.5% (letter_A) to 93.9%, at most 3.0% with
none (letter_A). On cameras 1/2 the T2 range is 74.5-88.3% and 70.7-83.5%. Full per-label tables:
`logs/lsu_detection_tables.md` and `results/lsu_detection_report.csv` (`group_by = label`).

## Observations

1. **Hands are almost always "present" in the provided data**: two hands in 82% (T2) and 89% (T1) of frames, no hand
   in under 1%. This is a property of Holistic, not proof that the hand is visible: 10.6-11.6% (T2) and 7.1-7.6%
   (T1) of frames carry a hand that our plausibility rule flags, and the comparison with MediaPipe Tasks shows that
   Tasks reports no hand in many of these frames (`docs/lsu_tasks_vs_provided.md`).
2. **The signer matters more than the sign.** S06 (T2) and S10 (T1 and T2) often have only one hand (S06 T2 left
   hand 38.6%, S10 T1 left hand 61.4%, camera 0); this looks like a resting position that keeps the non-dominant hand
   out of the hand model's reach (not checked visually). Flagged rates also cluster by signer: the right hand of S01,
   S04 (T2) and S01, S03 (T1), the left hand of S07, S09, S10 (T2) and S07, S09 (T1). A signer-specific resting
   posture explains this better than the signs do.
3. **Camera 2 (signer's right side) has the fewest two-hand frames** (T2 77.7% vs 85.3% on camera 0), as expected:
   from that side the left hand is more often hidden behind the body or the right arm. On camera 2 the S01, S06 and
   S10 two-hand rates drop to 45-50% (T2, `logs/lsu_detection_tables.md`).
4. **For modelling:** the dominant (right) hand is present in 96% of T2 camera-0 frames, so a model trained on these
   landmarks will rarely see a missing dominant hand; the webcam demo will (Tasks: ~58% on 5 test videos). Train with
   hand dropout and the mask channel (`docs/lsu_tasks_vs_provided.md`).
