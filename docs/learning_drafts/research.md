# Learning draft: datasets, licenses and evaluation (for LEARNING.md)

## What a sign-language dataset license usually restricts, and why

A sign-language video shows a real person's face, body and hands. That is **personal data**: a face is enough to
identify someone, and in a small Deaf community even a signing style can be recognizable. Datasets are therefore often
released under a **restricted-use license** instead of a fully open one. Typical rules:

- **Research only / no commercial use.** Participants agreed to help research, not a company's product.
- **No redistribution.** You may not pass the data (or parts of it) to others; each person must request access, so
  the owners know who uses it and can enforce the rules. LSU-DS clause 4: "The LICENSEE will not provide or transfer
  the LSU Dataset totally or partially to third parties."
- **No re-identification.** Don't try to find out who the signers are, and don't show their identity in your paper.
- **Cite the dataset**, sometimes also link the license (LSU-DS requires both).
- Sometimes: **share your code** (LSU-DS clause 7) so others can reproduce results.

What is often *not* written down: whether you may publish **derived data** (landmarks, features) or **trained
models**. Landmarks look anonymous, but they are still computed from the restricted videos, and a face mesh can
carry identifying information. Model weights are a grey zone. The safe habit: if the license does not clearly allow
it, don't publish it, and ask the authors in writing.

Open licenses work differently. Creative Commons licenses have building blocks: **BY** (give credit), **NC**
(non-commercial only), **SA** (share derived work under the same license) and **ND** (no derivatives: you may not
share modified versions). LSA64 is CC BY-NC-SA on one official page and CC BY-NC-ND on another, which is a good
example of why you should read the license on every page and ask when they conflict.

## Signer-independent evaluation

In sign recognition, the same person usually signs every sign several times. If repetitions of one signer appear in
both training and test sets, the model can recognize **the person's style** (body shape, speed, camera position)
instead of the sign. Accuracy then looks great but says little about new users.

**Signer-independent** evaluation keeps every test signer completely out of training. The standard version is
**leave-one-signer-out (LOSO)**: with 10 signers you run 10 folds; in each fold one signer is the test set, the other
9 are used for training (and one of them can be held out for validation and early stopping). You report the mean and
standard deviation over the folds. LSU-DS's published baseline used exactly this scheme (1 test signer, 1 random
validation signer, 8 training signers). Signer-dependent splits (random 80/20 over all videos, as in the original
LSA64 baseline) give higher, non-comparable numbers.

Why the spread across folds matters: with only 10 signers, one unusual person (for example, a signer who switches
the dominant hand between repetitions, as LSU-DS signer 3 did) can move the mean by several points. Always show
per-fold results or a confidence interval.

## Why low-resource sign languages matter

There is no single universal sign language: Uruguay has LSU, Argentina has LSA, and they differ. Uruguay recognized
LSU by law in 2001 as "la lengua natural de las personas sordas" (Ley 17.378). But large isolated-sign datasets
exist only for a few languages (e.g., WLASL for American Sign Language, AUTSL for Turkish). For LSU, the first public recognition
dataset (LSU-DS, 2022) has 10 signers and 23 isolated signs. Recording more data is slow and expensive: you need
fluent signers, interpreters, consent, ethics approval and careful annotation.

So a practical question for a small community is: **how many signers should we record?** A learning curve (accuracy
as a function of the number of training signers) answers it with data instead of guesses. And landmark-only models
are small enough to run in a web browser, so video never leaves the user's device, which helps privacy. Technology for
a Deaf community should be built *with* that community (for LSU, e.g., ASUR or CINDE, both partners of LSU-DS), not
only *about* it.

## Interview questions and answers

**Q1. Why can't you just publish the landmarks you extracted from LSU-DS? They are only numbers.**
A. The license forbids transferring the dataset "totally or partially", and the provided landmarks are part of it.
Our own landmarks are computed from the restricted videos, so the conservative reading treats them the same way.
They can also carry identifying information (face mesh, body proportions). I publish code and aggregate results only.

**Q2. What is the difference between signer-dependent and signer-independent evaluation, and which one did you use?**
A. Signer-dependent splits put the same people in train and test; signer-independent splits keep test signers unseen.
I use leave-one-signer-out over the 10 LSU-DS signers, which matches the published LSU-DS baseline protocol, so the
comparison is fair and the numbers reflect performance on new users.

**Q3. LSA64 has 3,200 videos. Why is it not a great proxy for real signing?**
A. Its 10 subjects were non-signers who learned each sign from a video during the session, and they wore fluorescent
gloves. Real users are fluent and bare-handed, and the gloves change how hands look to MediaPipe, so I measure
hand-detection rates instead of assuming they are fine. So LSA64 is good
for pretraining and for a public demo, but its accuracy says little about native signers.

**Q4. The published LSU-DS baseline is 93.43% top-1. How do you compare a landmark model against it fairly?**
A. Same task (23 signs), same camera (front, cam0) and the same signer-independent 10-fold protocol. I also report
what differs: their model uses RGB video plus OpenPose with a pretrained network and only a retrained final layer;
mine uses landmarks only and has under 1M parameters. I report mean and standard deviation over folds and seeds,
because they reported a single number.

**Q5. You found that the website says "Olor" but the paper says "Sucio" for sign 12. What do you do?**
A. I don't silently pick one. I use the paper's table, because it is the only source that maps IDs to glosses, flag
the conflict in the docs, check the per-sequence metadata files, and ask the authors. The paper also says signer 9
performed "olor" instead of "sucio", so those samples are a known source of label noise and I report it.
