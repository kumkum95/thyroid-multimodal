# DEX-Thyroid

Disentangled **EX**ogenous/endogenous clinical fusion for thyroid ultrasound.

## What this project claims

Not a higher AUC. The best published model on ThyroidXL reports 0.9935
patient-level ROC-AUC -- a figure this repo has **not been able to verify**, and
which an independent group reproduces at 79.41 (see *Comparison targets*) -- so
there is probably no headroom to chase. This project measures,
honestly, **what the clinical modality actually contributes** — and the answer
may well be "less than the literature implies."

Six gaps in the existing work, each mapped to an experiment:

| Gap | What nobody has done | Experiment |
|---|---|---|
| 1 | Used ThyroidXL's age and sex at all | M1, M4 |
| 2 | Reported a clinical-only baseline | **M0, M2** |
| 3 | Separated image-derived TI-RADS from exogenous demographics | M4 vs M5 |
| 4 | Checked performance by sex / age band | subgroup tables |
| 5 | Tested whether a *fusion* model transports across centres | external validation |
| 6 | Asked whether reported SOTA is inflated by mask shortcuts | controls A–G |

## Results so far

Patient level, ThyroidXL official test split (739 patients, 47.8% malignant),
every model fitted on the 3354 train patients. Published comparators in italics.

| Model | Inputs | Test AUC | Reads pixels? |
|---|---|---|---|
| M1 | age + sex | 0.6186 [0.584, 0.659] | no |
| *published* | *image only, EfficientNet-B0* | *0.921* | yes |
| M0 | TI-RADS only | 0.9287 [0.912, 0.945] | no |
| M2 | age + sex + TI-RADS | 0.9404 [0.924, 0.955] | no |
| M6 | image + age + sex + TI-RADS | 0.9368 (ECE 0.1912) | yes |
| M2 | — see above — | 0.9404 | no |
| M3 | image only | 0.9421 (ECE 0.0541) | yes |
| Control B | mask geometry only | 0.9602 [0.947, 0.973] | no |
| — | mask geometry + TI-RADS | **0.9858** | **no** |
| *published* | *RCAF, image + mask (Sci Rep 2026)* | *0.9935 -- unverified* | yes + mask |
| Control F | mask **solidity** alone, one scalar | **0.9864** | no |
| Control F | frozen ImageNet probe on the **mask alone** | **0.9957** | mask only |
| Control G | image + mask, masks aligned | 0.9937 | yes + mask |
| Control G | image + mask, masks shuffled **within** patient | 0.9937 | yes + mask |
| Control G | image + mask, masks shuffled **between** patients | **0.7620** [0.738, 0.786] | yes + mask |

Three things follow, none of which required training a vision model:

1. TI-RADS alone (0.9287) beats the published image-only model (0.921).
2. Mask contour alone (0.9602) beats TI-RADS, significantly: DeLong z = +3.06,
   p = 0.0022. Area alone manages 0.6286, so it is shape, not nodule size.
   Control F now names the shape feature — solidity, 0.9864 by itself — and
   shows it is annotation rather than anatomy: it persists at 0.9942 *within*
   a single TI-RADS category, and vanishes to 0.5808 on another cohort's masks.
   The probe on the bare mask reaches 0.9957, above the published SOTA.
3. Contour plus TI-RADS reaches 0.9858 against a published 0.9935 (unverified)
   that uses a gated image-and-mask model. On that unconfirmed figure the entire
   learned-vision apparatus is worth roughly +0.008 over two human-derived
   annotations; against the best *image-only* result in the literature that has
   actually been read -- 94.98, Zhang et al. -- it is worth nothing at all.

Fusion did not help. M6, with every input available, scored 0.9368 against
M3's 0.9421 on image alone, and its calibration error more than tripled, from
0.0541 to 0.1912. The AUC difference is 0.005 on 739 patients from a single
seed, which is inside the noise -- so the claim is "no gain", not "harm", until
more seeds and a paired DeLong test are in. The calibration gap is large enough
to be worth reporting now, and is consistent with the 21.6-point train/test
prevalence shift being amplified by a model with more parameters to overfit.

Note also that M3 at 0.9421 already exceeds the published image-only 0.921,
using EfficientNet-B0 at 256px for 20 epochs rather than the published B4 at
384px -- a deliberately reduced setting chosen to fit Kaggle's 9-hour limit, so
this is a floor on image-only performance, not a ceiling.

Mask geometry also recovers the radiologist's TI-RADS category at QWK 0.6545
and Spearman +0.672, so the contour encodes much of the human's assessment --
but not all of it: TI-RADS still adds +0.0256 over geometry (p = 3.8e-06), so
the two are overlapping, not interchangeable. Calling their fusion circular
would be wrong.

## Image and fusion models

Four configurations, three seeds each, EfficientNet-B0 at 256px for 20 epochs on
2x T4. Patient level on the official test split, 739 patients. These are the
re-runs after the gate fix; the superseded first pass is in
[the retracted run](#retracted-the-first-fusion-pass) below.

| Config | Inputs | seed 0 | seed 1 | seed 2 | mean | sd | ensemble | mean ECE |
|---|---|---|---|---|---|---|---|---|
| M3 | image | 0.9421 | 0.9287 | 0.9373 | 0.9360 | 0.0068 | 0.9464 | 0.0813 |
| M4 | image + age + sex | 0.9189 | 0.9341 | 0.9432 | 0.9321 | 0.0123 | 0.9408 | 0.0734 |
| M5 | image + TI-RADS | 0.9523 | 0.9551 | 0.9589 | **0.9554** | 0.0033 | **0.9626** | 0.0948 |
| M6 | image + age + sex + TI-RADS | 0.9441 | 0.9461 | 0.9544 | 0.9482 | 0.0055 | 0.9559 | 0.1218 |

Paired DeLong on the seed-averaged ensembles, same 739 patients:

| Comparison | Difference | z | p |
|---|---|---|---|
| M3 vs M4 | +0.0055 | +1.507 | 0.132 |
| M3 vs M5 | **-0.0162** | -2.860 | **0.00423** |
| M3 vs M6 | -0.0096 | -1.290 | 0.197 |
| M4 vs M5 | **-0.0218** | -3.663 | **0.000249** |
| M4 vs M6 | -0.0151 | -2.001 | 0.0454 |
| M5 vs M6 | +0.0067 | +1.572 | 0.116 |

Mean modality gates on the test set, which is what makes the table above
readable at all:

| Config | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| M4 | image 1.000 / exo 0.000 | image 1.000 / exo 0.000 | image 1.000 / exo 0.000 |
| M5 | image 0.548 / endo 0.452 | image 0.384 / endo 0.616 | image 0.486 / endo 0.514 |
| M6 | image 0.410 / exo 0.268 / endo 0.322 | image 0.000 / exo 0.000 / endo 1.000 | image 0.279 / exo 0.162 / endo 0.559 |

**The endogenous modality fuses; the exogenous one does not.** M5 mixes the
image and TI-RADS in all three seeds and beats image-only by +0.0162
(p = 0.00423) -- and it beats both of its own parts, since TI-RADS alone is
M0 at 0.9287 and the image alone is 0.9464. That is a genuine fusion gain, not
one branch winning. M4's gate, given age and sex, goes to image 1.000 in all
three seeds and lands within noise of M3 (p = 0.132). So once the image is in
the model, the radiologist's TI-RADS category still adds information and
demographics add none, and the direct M4-vs-M5 contrast is the strongest
comparison in the table at p = 0.000249. **Gap 3 is closed, and in the
direction opposite to our retracted reading.**

Two honest caveats. First, M4's gate is still hard-saturated at 1.000/0.000
despite the entropy penalty, so "the gate judged age and sex worthless" is weak
evidence on its own; the load is carried by M4's AUC being unchanged from M3's,
which does not depend on the gate being well-behaved. The difference from the
retracted run is that the collapse now points at the *informative* modality
rather than away from it. Second, M6 seed 1 collapsed to TI-RADS-only
(image 0.000) and still scored 0.9461, above every M3 seed -- a learned MLP on
thermometer-encoded TI-RADS beating the plain logistic M0 at 0.9287. That seed
should not be read as a fusion result.

**Adding demographics on top of TI-RADS does not help and may hurt.** M5 0.9626
against M6 0.9559, p = 0.116: not significant, but the point estimate goes the
wrong way in all three seeds, and M6's mean ECE is the worst in the table at
0.1218 against M5's 0.0948. The three-way gate has more ways to misallocate and
nothing extra to gain.

**Fusion still costs calibration**, though less than the retracted run
suggested: mean ECE 0.0813 for M3 against 0.1218 for M6, against a 21.6-point
train/test prevalence shift that a larger model has more capacity to overfit.

### Subgroups, M3-M6

Mean AUC over three seeds, patient level, same test split.

| Subgroup | n | prevalence | M3 | M4 | M5 | M6 |
|---|---|---|---|---|---|---|
| sex = male | 86 | 0.62 | 0.9560 | 0.9438 | 0.9821 | 0.9804 |
| sex = female | 653 | 0.46 | 0.9336 | 0.9313 | 0.9520 | 0.9435 |
| age < 40 | 225 | 0.56 | 0.9197 | 0.9165 | 0.9437 | 0.9419 |
| age 40-55 | 270 | 0.53 | 0.9392 | 0.9370 | 0.9566 | 0.9462 |
| age >= 55 | 238 | 0.34 | 0.9455 | 0.9427 | 0.9575 | 0.9467 |

M5 is the best configuration in every subgroup, so the fusion gain is not
carried by one slice. The male column looks strong but n = 86 with 53 positives,
so the per-seed CIs there span roughly 0.91-0.99 and it should not be reported
as a sex advantage. The age gradient is the finding that holds: **patients under
40 are the hardest group for every configuration**, 0.9197-0.9437 against
0.9455-0.9575 for the over-55s, a consistent ~0.025 gap in the age band where
prevalence is *highest* (0.56 against 0.34). That is the clinically wrong
direction for a screening aid and is worth reporting as such.

### RETRACTED: the first fusion pass

The first twelve runs are kept here because the retraction is part of the
finding. Their numbers were:

| Config | seed 0 | seed 1 | seed 2 | mean | sd | ensemble |
|---|---|---|---|---|---|---|
| M3 | 0.9421 | 0.9287 | 0.9373 | 0.9360 | 0.0068 | 0.9464 |
| M4 | 0.5811 | 0.9513 | 0.6276 | 0.7200 | **0.2017** | 0.9254 |
| M5 | 0.9353 | 0.9379 | 0.9349 | 0.9361 | 0.0016 | 0.9379 |
| M6 | 0.9368 | 0.9245 | 0.9288 | 0.9301 | 0.0062 | 0.9368 |

**These runs did not fuse anything.** The saved gates show every multimodal
configuration drove one modality to 1.0000 and the rest to 0.0000:

| Config | seed 0 | seed 1 | seed 2 |
|---|---|---|---|
| M4 | exo 1.0000 | image 1.0000 | exo 1.0000 |
| M5 | endo 1.0000 | endo 0.9434 | endo 1.0000 |
| M6 | endo 0.9871 | endo 1.0000 | endo 1.0000 |

So M5 and M6 were TI-RADS-only models with the image branch switched off, and
M4 was a coin flip between age-and-sex-only (0.5811, 0.6276, against M1's
0.6186) and image-only (0.9513). The reading we published from that table --
that M5 and M6 being indistinguishable from M3 shows fusion adds nothing -- does
not follow: two unrelated single-modality models happening to score alike says
nothing about fusion. The re-run above reverses it.

M4's instability there was our architecture's fault, not a result about
demographics. Two of three seeds landed at 0.5811 and 0.6276, within noise of
M1's 0.6186, and their validation AUCs were 0.6137 and 0.5936 -- so those runs
failed to train rather than overfitting. The mechanism was the softmax gate
collapsing onto the exogenous branch early and starving the image branch of
gradient, which is exactly what the gates did in a smoke test with uninformative
images (image 0.0004, exogenous 0.9965). With the fix, M4's three seeds span
0.9189-0.9432 instead of 0.5811-0.9513: sd 0.0123 against 0.2017.

The fix: softmax temperature 2.0, a five-epoch warmup blending gates toward
uniform, and a normalised-entropy penalty of 0.05 in the loss. **Gate
saturation is itself a reportable fusion-stability finding** -- an
unreported-gate paper with these three M4 seeds would have published
"demographics destabilise fusion" from an optimisation artefact.

## Control C: burned-in annotation

All 11,635 images scored for near-saturated straight runs, aggregated to
patients by mean.

| Split | Benign | Malignant | p | Annotation-only AUC |
|---|---|---|---|---|
| train (3354) | 0.012814 | 0.008202 | 2.5e-16 | 0.5927 |
| test (739) | 0.012347 | 0.007958 | 8.0e-06 | 0.5936 |

Burned-in annotation does differ by class, highly significantly, and in the
direction opposite to the obvious guess: **benign** scans carry more overlay.
But it is a weak predictor at 0.593, so it cannot account for M3's 0.9360. The
image models are not mainly reading calipers.

## External validation on Jiaxing: the pipeline learns nothing here

> **Read this before the numbers below.** This section once concluded "the
> image model does not transport." That conclusion is withdrawn, and the
> replacement is narrower and worse for us: **our pipeline extracts no signal
> from this cohort at all**, in-domain or transferred, so it cannot be used to
> test transport in either direction. The evidence is in
> *What the in-domain runs settled* below. The bag cap described next was the
> first suspect and turned out not to be the cause.

> Every Jiaxing number in the original write-up was computed with
> `--max-images 6`, a bag cap that is harmless on ThyroidXL and destructive on
> Jiaxing:
>
> | | patients | median bag | max bag | >6 images | images discarded by the cap |
> |---|---|---|---|---|---|
> | ThyroidXL test | 739 | 3 | 8 | 0.5% | **0.4%** |
> | Jiaxing | 842 | 9 | 31 | 76.6% | **43.4%** |
>
> The cap was chosen on a cohort where it never binds, and it silently removed
> nearly half the external cohort's evidence while truncating three patients in
> four. The discarded frames are not redundant copies: ThyroidXL ships frames
> already cropped to the scan region, Jiaxing ships raw sweep frames complete
> with scanner UI, depth scale and body marker, so frames differ in whether
> they show the lesion at all. Dropping frames here can drop the lesion.
>
> What settled it was training M3 on Jiaxing in-domain, which should have
> separated "does not transport" from "architecture too weak." It pooled to
> **0.5345 [0.4942, 0.5742]** over all 842 patients — no better than the 0.5483
> it had transferred at, and a CI containing chance. Training loss fell to
> 0.25–0.34 while specificity collapsed to 0.08–0.21 at sensitivity 0.87–0.96:
> the model fit its truncated bags and predicted the 62% prior on everything
> else. An in-domain model that cannot beat chance on a cohort whose own
> authors reach 0.65–0.81 with plain Maxpool MIL is not evidence about
> transport; it is evidence the harness was broken for this cohort.
>
> The in-domain run was repeated with `--max-images 32`, covering the largest
> bag. It did not help — it came out slightly worse. The capped measurements
> are kept below, unaltered, because they are what was run.

Jiaxing cohort (Sci Data 11:1272, figshare 27021604, CC BY 4.0): 8,500 images
from 842 patients, 524 malignant, labels from surgical pathology, evaluated
patient-grouped. The three M3 checkpoints are applied as they are -- nothing
retrained, and the calibration temperature and operating threshold carried over
from ThyroidXL's *validation* split, since refitting either here would turn a
transport test into an in-domain one.

| | ThyroidXL test | Jiaxing |
|---|---|---|
| seed 0 | 0.9421 | 0.5504 |
| seed 1 | 0.9287 | 0.5459 |
| seed 2 | 0.9373 | 0.5308 |
| **ensemble** | **0.9464** | **0.5483** [0.5063, 0.5875] |
| prevalence | 0.4777 | 0.6223 |

**A drop of 0.398, with the CI's lower bound at 0.5063 -- barely above chance.**

**The reload path was verified before this was believed.** A drop that large is
as likely to be a pipeline fault as a finding, so the same `load_fitted` path,
the same checkpoints and the same temperature were used to re-score ThyroidXL's
own test set: 0.9415 / 0.9278 / 0.9286 on a stratified 200-patient subset,
against the reported 0.9421 / 0.9287 / 0.9373. Within sampling noise. The
failure is in the transfer, not the harness.

The failure is not saturation. Scores still span 0.005 to 0.97, so the model is
confidently discriminating something -- it is simply not the label:

| seed | mean score, malignant | mean score, benign | separation |
|---|---|---|---|
| 0 | 0.3701 | 0.3248 | +0.045 |
| 1 | 0.2875 | 0.2477 | +0.040 |
| 2 | 0.4101 | 0.3896 | +0.021 |

Calibration goes with it: ECE 0.299, and at ThyroidXL's 95%-sensitivity
threshold the model delivers 68.9% sensitivity and 37.4% specificity on a
62%-prevalence cohort.

### Is the signal absent, or just not transported?

Two readings fit 0.548 and the transfer number alone cannot separate them. Two
further measurements do.

A frozen ImageNet EfficientNet-B0 -- the same backbone with none of our thyroid
training -- mean-pooled per patient and cross-validated with patient grouping
reaches **0.5622**, only +0.0139 above our transferred model. So generic
features do no better, but the probe shares our preprocessing and is a weak
learner, so on its own this is not evidence either way.

The dataset's own authors settle it. Their Table 2, five-fold on batch 2:

| Model | AUROC range |
|---|---|
| ThyUS2Path (theirs, ResNet-34 + dual attention) | 0.708 – 0.790 |
| Maxpool MIL | 0.652 – 0.805 |
| Meanpool MIL | 0.647 – 0.737 |

**So the signal is there and we are not getting it.** Trained on this cohort,
a plain MIL model reaches roughly 0.75; arriving from ThyroidXL, ours reaches
0.548.

This was read at the time as a transport failure. It is not, or at least not
demonstrably: our own in-domain model, trained on this cohort with the same
capped bags, reached 0.5345 — so "we are not getting it" holds whether we
arrive from ThyroidXL or train here. That points at the harness, and the cap
was found in it. The sentence "the paper states no preprocessing at all, so
part of the gap may be ours" was written as a hedge below; it turned out to be
the answer.

Two caveats kept rather than smoothed. The paper states no preprocessing at all
-- no input size, no normalisation, no augmentation -- so there is nothing to
compare our pipeline against, and part of the gap may be ours. And the paper
does not say in words whether Table 2 is patient-level, nor resolve whether
batch 2 was held out or itself cross-validated; the architecture implies
patient-level, but it is inferred rather than stated.

### In-domain run 1 (capped bags), for the record

Patient-grouped 5-fold, validation carved patient-level inside each fold,
temperature and threshold fitted per fold on its own validation split.

| fold | n test | AUC | AUPRC | ECE | sens | spec |
|---|---|---|---|---|---|---|
| 0 | 169 | 0.4876 | 0.5757 | 0.061 | 0.939 | 0.085 |
| 1 | 168 | 0.4944 | 0.5886 | 0.152 | 0.870 | 0.162 |
| 2 | 169 | 0.5130 | 0.6941 | 0.184 | 0.905 | 0.208 |
| 3 | 168 | 0.6261 | 0.7154 | 0.090 | 0.962 | 0.113 |
| 4 | 168 | 0.6270 | 0.7161 | 0.097 | 0.913 | 0.203 |
| **pooled OOF** | **842** | **0.5345** [0.4942, 0.5742] | | | | |

Per-fold mean 0.5496 ± 0.0633.

### What the in-domain runs settled

Lifting the cap to 32, covering the largest bag, made it slightly worse:

| | capped (6) | uncapped (32) |
|---|---|---|
| fold 0 | 0.4876 | 0.4934 |
| fold 1 | 0.4944 | 0.4435 |
| fold 2 | 0.5130 | 0.4867 |
| fold 3 | 0.6261 | 0.5466 |
| fold 4 | 0.6270 | 0.4701 |
| per-fold mean | 0.5496 ± 0.0633 | 0.4880 ± 0.0339 |
| **pooled OOF (842)** | **0.5345** [0.4942, 0.5742] | **0.4957** [0.4533, 0.5356] |

Both CIs contain 0.5 and the uncapped one is centred on it. **The cap was not
the cause.** Restoring 43% of the images bought nothing, so whatever the
authors' Maxpool MIL reads at 0.652–0.805, our pipeline is not reading it.

That verdict rests on the test folds, and the validation folds appeared to
disagree — every one of the ten peaked at val AUC 0.53–0.70. They do not
disagree; the val figures are an artefact of reporting the best epoch:

| | mean best-epoch val | mean test | gap |
|---|---|---|---|
| all 10 folds, both runs | 0.6312 | 0.5188 | **+0.1124** |

**Correlation between a fold's best val AUC and its test AUC: r = −0.008.**
Across ten folds, knowing the validation peak tells you nothing about the test
result — which is what a selection artefact looks like and not what a real but
noisy signal looks like. The magnitude agrees too. A validation fold is ~101
patients at 62.2% prevalence, giving a Hanley–McNeil SE of 0.0596 at AUC 0.50,
so the expected maximum over k epochs of a model whose true AUC is exactly 0.50
is 0.581 at k=10 and 0.602 at k=20. Observed: 0.6312. A genuinely chance-level
model, selected the way these were, produces almost exactly the validation
curves we saw.

So the honest statement is that M3 on Jiaxing is at chance, the apparent
mid-training learning was noise, and the three Jiaxing numbers — transfer
0.5483, capped in-domain 0.5345, uncapped in-domain 0.4957 — are one finding,
not three.

### What is left to explain: preprocessing was tested and refuted

The dataset's own authors reach 0.647–0.805 on these images with Maxpool and
Meanpool MIL, so the signal is there and the difference is in the pipeline, not
the data. The obvious suspect was preprocessing, and it is visible by eye:
ThyroidXL ships frames already cropped to the scan region — uniformly 727×532
for 91% of patients, no chrome — while Jiaxing ships raw scanner screenshots
with black letterbox, a depth scale down one edge, a measurement panel and a
body-marker icon, and both are squashed to 256×256.

One correction to how this was first written here: ThyroidXL's frames are
scan-region crops, **not** tight nodule crops. Measured against the shipped
masks the nodule is a median 4.6% of the frame (IQR 2.6–8.8%), and 53% of
frames have it under 5%. So the cohorts differ in chrome, not in how tightly
the lesion is framed, and the crop experiment below tests the chrome
difference only — which is what it was built to do, but the premise was
stated too strongly.

`src/uscrop.py` crops the scan region out of the frame. Building it took three
tries, each of which cut off the pathology, and the reason is worth stating:
**a hypoechoic nodule is dark, and so are deep tissue and acoustic shadow**, so
every "drop the untextured band" rule deletes the finding preferentially. The
working rule peels chrome inward from the four edges only, capped, and never
touches the interior. Audited on 500 random frames before use: median 94.9% of
the frame kept, mean 90.8%, more than 20% removed on only 10.6% of frames.

It does not help. Frozen ImageNet EfficientNet-B0, patient-grouped 5-fold:

| arm | AUC |
|---|---|
| Jiaxing 256, no crop | 0.5622 |
| Jiaxing 256, **cropped** | **0.5320** |
| Jiaxing 384, **cropped** | **0.5518** |

Cropping makes it worse and resolution does not recover it. Chrome is not the
problem and neither is the lesion being too small after the resize. Both
hypotheses are refuted rather than merely unconfirmed.

### The same probe on ThyroidXL: 0.7776

Running the identical probe on the home cohort is what makes any of the above
readable, and it is the measurement that reframes this section:

| cohort | frozen ImageNet probe, patient-grouped |
|---|---|
| ThyroidXL test (739 patients) | **0.7776** |
| Jiaxing (842 patients) | **0.5622** |

Same backbone, same preprocessing, same code path, no thyroid training in
either case, and 0.22 between them. Two consequences.

**Our preprocessing is not broken.** It extracts a great deal on ThyroidXL. The
cohorts genuinely differ for this family of methods; the pipeline is not
mishandling ultrasound in general.

**"ThyroidXL is an unusually easy cohort" becomes assertable.** It had been
held because it leaned on a withdrawn row; it now rests on a neutral
instrument. Generic ImageNet features that have never seen a thyroid reach
0.7776 on ThyroidXL — matching what the Jiaxing authors' purpose-built
ResNet-34 with dual attention reaches on *their* data (0.708–0.790).

That number deserves an uncomfortable reading alongside the comfortable one.
0.7776 from features with no thyroid training is either genuinely obvious
malignancy signal, or an acquisition shortcut that generic features pick up.
Controls A–D cleared masks and calipers specifically, and the caliper control
itself scored 0.593 on ThyroidXL, so at least one such shortcut exists there
and is substantial. The probe cannot separate the two readings, and this README
does not claim it can.

### How much is patient grouping worth here?

The authors' Table 2 does not state whether it is patient-level. With a median
of 9 frames per patient, that matters: an image-level split puts a patient's
frames on both sides. Measured on Jiaxing with the frozen probe, 256px, no
crop, varying only the protocol:

| protocol | rows | AUC |
|---|---|---|
| patient-level, mean-pooled, grouped | 842 patients | 0.5622 |
| frame-level, **grouped by patient** | 8,500 frames | **0.5195** |
| frame-level, **grouping off** | 8,500 frames | **0.6401** |

**Dropping patient grouping is worth +0.1206** on a model that is at chance
when the grouping is honest. And that is a *lower bound* on the effect for a
trained model: the probe's features are frozen and cannot specialise to
individual patients, whereas an end-to-end network can memorise patient
appearance directly.

So the authors' 0.708–0.790 is reachable on this cohort without any
patient-level signal at all. This is not a claim that they leaked — their
protocol is unstated, and an unstated protocol is not a flawed one. It is a
quantified statement that the comparison which made our 0.4957 look like a
failure is not a like-for-like comparison until their protocol is known.

**Where that leaves Jiaxing.** Our patient-grouped in-domain result is 0.4957,
our patient-grouped probe is 0.5622, and an honest frame-level probe is 0.5195.
Three protocols, all at chance, and the one number in the literature that beats
them comes from a protocol that is not specified. Jiaxing still yields no
external evidence about this project's models — but it is no longer evidence
against them either, and the open question has moved from our pipeline to the
benchmark comparison.

### The pattern across three external cohorts

| Cohort | What was tested | ThyroidXL | External |
|---|---|---|---|
| DDTI | geometry → TI-RADS (QWK) | 0.5967 | 0.1321 |
| TN3K | mask geometry → malignancy | 0.9602 | 0.6840 |
| Jiaxing | image model → malignancy | 0.9464 | *withdrawn — pipeline at chance in-domain too* |

Two external tests stand, not three. DDTI and TN3K are unaffected by any of the
above — neither is a multi-image bag cohort — so the pattern they show is
intact, but two rows support a weaker claim than three.

The reading that ThyroidXL is an unusually easy cohort is **now asserted**, on
evidence that does not depend on the withdrawn Jiaxing row. One frozen
ImageNet probe, run identically on both cohorts, scores 0.7776 on ThyroidXL
and 0.5622 on Jiaxing. Features that have never seen a thyroid separate
ThyroidXL patients about as well as a purpose-built model separates Jiaxing
ones. See *The same probe on ThyroidXL* above, including the shortcut reading
that number also permits.

## Gap status

| Gap | Status | Evidence |
|---|---|---|
| 1 age and sex used at all | **closed** | M1 = 0.6186 alone; M4 = 0.9408 vs M3 0.9464, p = 0.132 -- no gain over the image, gate goes to image 1.000 |
| 2 clinical-only baseline | **closed** | M0 = 0.9287, M2 = 0.9404 |
| 3 endogenous vs exogenous split | **closed** | M5 0.9626 > M3 0.9464, p = 0.00423, gates mixed; M4 vs M5 p = 0.000249 |
| 4 performance by sex / age band | **closed** | M0-M2 in outputs/week1_real; M3-M6 above -- under-40s worst for every config |
| 5 does anything transport across centres | **open** | DDTI and TN3K both fail and stand. Jiaxing yields nothing either way: our pipeline is at chance on it in-domain (0.5345 capped, 0.4957 uncapped) and so is a frozen probe (0.5622), while cropping and higher resolution were tested and made it no better. The one literature number that beats these comes from an unstated protocol, and dropping patient grouping is worth +0.1206 on this cohort. Fusion itself remains untested externally -- no public cohort has TI-RADS *and* pathology except Stanford cine-clip, which has 17 malignant nodules |
| 6 is SOTA inflated by mask shortcuts | **answered: yes** | The masks encode the label. Solidity alone scores 0.9864, holds at 0.9942 *within* TI-RADS 4, and falls to 0.5808 on TN3K's masks, so it is annotation and not margin biology. The frozen probe on the bare mask reaches 0.9957, above every published result on this benchmark that has actually been read (best image-only 94.98; best ground-truth-mask method 99.21). DeLong against TI-RADS z = +6.24 (p = 4.5e-10); the cohort gap is +0.4057 [+0.3574, +0.4514] on disjoint bootstrap intervals. RCAF's own shuffled-mask control appears unable to see this, because it permutes masks WITHIN a patient and so never moves the label; its own ablation reportedly drops to 0.6388 when masks are zeroed -- both figures UNVERIFIED, see the provenance warning in *What RCAF's own numbers say*. Any model taking ground-truth masks at inference -- the SOTA takes a segmentation-masked image as its second branch -- is reading an annotation that already encodes the answer. Control E additionally shows ROI-ablation cannot audit this cohort: painting the nodule's shape at a spot that misses it scores 0.9283. Separately, and not explained by masks, an acquisition component survives: non-lesion brightness scores 0.6228 and adds over TI-RADS at p = 0.0036 |

## Why the design is deliberately plain

A reviewer's first question is "is your gain from fusion, or from a fancier
backbone?" So: standard backbone, tiny clinical branches, and all the rigour in
the protocol. Every configuration differs from its neighbour by exactly one
input.

## Experiment grid

| ID | Inputs | Answers |
|---|---|---|
| M0 | TI-RADS only | The baseline nobody ran. If ~0.90, half the field's claims collapse |
| M1 | age + sex | Do bare demographics carry signal? |
| M2 | age + sex + TI-RADS | **Clinical-only baseline → headline** |
| M3 | image | Standard baseline, reproduces published 0.921–0.957 |
| M4 | image + age + sex | Uncontaminated exogenous gain -- measured at zero |
| M5 | image + TI-RADS | **Where the fusion gain actually is** (0.9626; Bijlani report 0.965) |
| M6 | image + age + sex + TI-RADS | Full model; no better than M5 |

The two comparisons that carry the argument: **M4 vs M5** (exogenous against
endogenous, with the image already in the model: p = 0.000249) and **M6 vs M2**
(does the image beat the clinic?).

## Protocol rules, enforced in code

- **Patient-level splits only.** With ~2.8 images per patient, an image-level
  split leaks the same nodule across the boundary and inflates AUC by several
  points. `splits.assert_no_patient_overlap` is called after every split.
- **Test split touched once.** Thresholds come from out-of-fold *training*
  predictions, never from test.
- **Bootstraps resample patients, not images.** Resampling images treats 2.8
  correlated views as independent and produces CIs that are too narrow.
- **Feature statistics fitted on train only** (age mean/std, TI-RADS encoding),
  reused unchanged on every external cohort.
- **TI-RADS uses thermometer encoding** — respects the ordering, unlike one-hot;
  stays non-linear in risk, unlike a raw scalar.
- **Masks are never a model input.** They are used only in the control
  experiments below.

## Anti-shortcut controls

The current ThyroidXL SOTA (RCAF, 0.9935 -- unverified) feeds mask information alongside the
image, and lists "mask-related shortcut analysis" as a gap it set out to
address. Those two facts together are worth testing:

- **A — mask-only model.** Train on the mask alone, zero pixel content. A high
  AUC here means masks leak the label.
- **B — mask geometry probe.** Logistic regression on area, perimeter,
  circularity, centroid. Identifies *which* property leaks.
- **C — caliper audit.** TN3K and DDTI carry burned-in diameter marks. Quantify
  prevalence by class; inpaint and re-evaluate.
- **D — label permutation.** Shuffle labels, retrain, confirm AUC → 0.5.
- **E — lesion ablation.** Delete the nodule, keep everything else, re-probe.
  Answers "is the score reading the lesion at all?" — and on this cohort it
  cannot be run the obvious way. See below.
- **F — mask leak, named.** Reduce each mask to interpretable shape scalars,
  find which one leaks, then try to kill the finding with a within-TI-RADS
  test and an independent cohort. `scripts/run_mask_leak_audit.py`.
- **G — the two-shuffle differential.** Permute masks within a patient, then
  across patients, and take the difference. The first keeps the label and the
  second moves it, so the gap between them is the leak with localisation
  value divided out. `scripts/run_shuffle_differential.py`.

### F — one scalar beats the radiologist, and it is not biology

Control B established that mask geometry scores 0.9602, above TI-RADS. That is
compatible with an innocent reading: irregular and lobulated margins *are*
malignancy signs, and a contour shows them. This control separates that reading
from the other one.

Start with the strongest single measurement. Feed the frozen ImageNet probe
**nothing but the mask** — a white blob on a black canvas, no tissue, no
texture, no pixel of ultrasound — and it scores **0.9957**.

The cleanest comparison is not against RCAF's unverified 0.9935 but against the
tiers already tabulated in Zhang et al. (arXiv 2610.29738, Table 1), whose
footnote reads "TU1.0 and Oracle radiomics require ground-truth masks at
inference":

| method class | ThyroidXL AUC |
|---|---|
| requires ground-truth masks at inference (TU1.0 / Oracle) | 99.21 / 98.90 |
| best image-only | 94.98 |
| same radiomics pipeline on *predicted* masks | 87.41 |
| **this repo: frozen probe on the bare mask, no image** | **99.57** |

The bare mask outscores all of them. That ordering is the argument: the entire
advantage mask-dependent methods hold over image-only ones is accounted for by
information in the mask that is not anatomy, because the mask with the anatomy
deleted scores higher than either. A backbone that has never seen a thyroid,
shown only the annotation's outline, is enough. Nothing about thyroid disease
explains that; it is a statement about the annotation.

The leak is almost entirely **solidity** — contour area divided by convex-hull
area, so 1.0 is perfectly convex and lower means notched.

| | ThyroidXL train | ThyroidXL test | TN3K test |
|---|---|---|---|
| solidity | 0.9844 | **0.9864** | **0.5808** |
| extent | 0.9604 | 0.9619 | 0.5633 |
| ellipse IoU | 0.9611 | 0.9605 | 0.5738 |
| circularity | 0.8721 | 0.8650 | 0.5863 |
| taller-than-wide | 0.8079 | 0.8039 | 0.6139 |
| *area fraction* | *0.6181* | *0.6279* | *0.6648* |
| *perimeter* | *0.5673* | *0.5798* | *0.6464* |

Read the last two rows first. **Size** behaves identically in both cohorts, at
roughly 0.6 — that is the genuine, modest diagnostic value of how big a nodule
is. Every **shape-regularity** feature, by contrast, is ~0.96 in ThyroidXL and
~0.57 in TN3K. Even taller-than-wide, a real ACR TI-RADS criterion, reads 0.80
here against 0.61 in TN3K, and 0.61 is what the clinical literature supports.

Three reasons this is not margin biology:

1. **Magnitude.** A single scalar off the annotation (0.9864) beats the full
   radiologist assessment (0.9287), our trained image model (0.9421), and the
   published image-only SOTA (0.921). Irregular margin is one of five ACR
   criteria and nothing in the literature puts it near 0.98 on its own.
2. **It is strongest where the radiologist saw no difference.** Holding
   TI-RADS fixed, solidity still separates: **0.9942 within the 215 TR4
   patients**, 0.9695 within the 297 TR5 patients. Added on top of TI-RADS,
   χ² = 320 on 1 df, p = 1.4e-71. Whatever the contour knows, the radiologist
   who graded the same image did not.
3. **It does not survive a change of annotator.** Identical code on TN3K's 614
   test masks gives 0.5808, with benign 0.9842 against malignant 0.9836 — the
   distributions coincide. A property of thyroid cancer would travel. A
   property of one annotation process would not.

Both comparisons are formal. Against TI-RADS on the same 739 patients, paired
DeLong gives **z = +6.24, p = 4.5e-10**. Across cohorts the bootstrap intervals
are disjoint by a wide margin — ThyroidXL 0.9864 [0.9784, 0.9930] against TN3K
0.5808 [0.5365, 0.6279], a difference of **+0.4057 [+0.3574, +0.4514]**. DeLong
does not apply to the second comparison because the two cohorts are different
patients, hence the bootstrap.

ThyroidXL's benign masks also cluster implausibly tightly: the interquartile
range of benign solidity is 0.9868–0.9917, a width of 0.005. Hand-traced
anatomy does not concentrate like that.

**Protocol note, so the comparison is like-for-like.** The solidity figures
above are 5-fold grouped CV, while the published 0.9935 (unverified) is fitted on train and
scored on the official test split. Refitting solidity the published way — one
logistic regression on the 3,354 train patients, scored once on the 739 test
patients — gives **0.9864**, the same number to four decimals. The 0.9957 for
the probe on the bare mask is CV within the test split only, since train
embeddings were not cached, so treat that one as indicative and the 0.9864 as
the directly comparable figure.

**What this does and does not establish.** It does not establish intent, and no
claim of intent is made here: the masks may have been drawn after pathology was
known, refined against it, or produced by a process nobody documented. What it
establishes is measurable and enough — in this release a contour predicts
pathology better than the image, better than the radiologist, and better than
any published model of either. The consequence is concrete, and the published
record now supplies most of the confirmation — see *What RCAF's own numbers
say* below. Whether the leak reaches deployment turns on whether test-time
masks are predicted rather than ground truth, which cannot be settled from the
data alone.

### What RCAF's own numbers say

> **Read the UNVERIFIED warning at the end of this section before using any
> number in it.** The article has never been retrieved; everything below is a
> summarised fetch, and an independent group reproduces RCAF twenty points
> lower than it claims.

RCAF (*Sci Rep* 2026, doi 10.1038/s41598-026-61342-8) claims the best published
result on ThyroidXL and is the one paper reported to have run a mask-shortcut
control. Read against control F, its numbers appear to support the leak rather
than exclude it.

Its shuffled-mask diagnostic (Table 12), ROC-AUC, *all values unverified*:

| configuration | ROC-AUC |
|---|---|
| naive mask-channel concatenation | 0.9901 |
| … with masks shuffled | 0.8840 |
| RCAF | 0.9935 |
| … with masks shuffled | 0.9925 |

RCAF reads its own 0.0010 drop as evidence that it does not depend on mask
integrity. That inference does not follow, because of how the shuffle is
defined: masks are permuted *across the valid frames of each test patient*. A
within-patient permutation moves a mask from one of a patient's frames to
another frame of **the same patient** — and every one of those masks carries
that patient's label. The permutation therefore destroys spatial alignment
while leaving the mask→label association entirely intact. That association is
exactly what control F measures. **A control that never moves the label cannot
detect a label leak**, and a between-patient permutation is the test that would.

Their mask-degradation ablation (Table 13) is the more telling one. Zeroing the
masks drops RCAF from 0.9936 to **0.6388**. Their own ablation therefore says
the model loses roughly 0.35 AUC when the mask is taken away, while control F
says the mask by itself is worth 0.9864. The account consistent with both
numbers is that RCAF is substantially a mask classifier.

> **UNVERIFIED — do not cite this section.** Every number in it, the 0.9935
> headline included, came from a partially summarised fetch rather than verbatim
> text. The article has since resisted three retrieval routes: nature.com
> redirects to login, the PMC copy serves a reCAPTCHA, and mirror access was
> refused. Nothing here has been checked against the printed tables.
>
> Two further reasons to treat it as provisional. First, an independent
> evaluation puts RCAF at **79.41 AUC / 62.92 BACC** on ThyroidXL — twenty
> points below its own claim, and last in that paper's comparison table (Zhang
> et al., arXiv 2610.29738, Table 1). It is therefore not established that
> 0.9935 reproduces at all. Second, RCAF's title reportedly contains the phrase
> "leakage-free evaluation", so it may already engage the argument made here;
> that cannot be assessed without reading it.
>
> The reasoning about within-patient permutation below is sound as an argument
> but rests on an unverified quotation of their method. Read the PDF before this
> section informs anything.

Two corrections to this README's own comparator, found in the same check, and
themselves unverified. The widely quoted **0.9939 appears to be RCAF's PR-AUC
rather than its ROC-AUC**, with the ROC-AUC at 0.9935; earlier drafts here
compared our ROC-AUC against their PR-AUC. Because the article could not be
retrieved, neither figure has been confirmed in either direction — the
correction is as provisional as the error it replaced. The figure was also
attributed to a "BioMedCLIP dual-branch, IEEE UBMK 2026" paper, which a
literature search could not locate at all. Drop that attribution.

### G — the control RCAF did not run

Their shuffle costs 0.0010 AUC. The one that moves the label costs **0.2317**.

Fusing the image embedding with an embedding of the bare mask and permuting the
mask rows across patients — so each patient keeps its own scan and is scored
with a stranger's contour, as a derangement over 20 seeds:

| arm | AUC |
|---|---|
| image only | 0.7776 |
| mask only | 0.9957 |
| image + mask, aligned | 0.9937 |
| image + mask, masks shuffled **within** patient | 0.9937 *(identity, see below)* |
| image + mask, masks shuffled **between** patients | **0.7620 ± 0.0124** |
| label permutation, harness check | 0.4754 |

The decomposition that follows:

| quantity | value |
|---|---|
| mask's total contribution over image alone | **+0.2160** |
| what survives a between-patient shuffle | **−0.0156** |
| leak — lost when the label moves | **+0.2316** |

Every bit of the mask branch's value is the label it carries. Once the contour
belongs to a different patient it is worth slightly *less* than nothing, the
fused model landing a touch below image-only because 1,280 uninformative
dimensions were added to it.

**The within-patient arm is not weak. It is a no-op, provably.** A patient's
score is the mean of its frames' features, and permuting that patient's masks
among its own frames leaves the *set* of masks unchanged, so the pooled mask
feature comes back bit-for-bit identical. For any patient-pooled model with a
separate mask branch, a within-patient mask permutation has exactly zero power
against a mask-shape shortcut — not low power, zero, by construction. It was
not estimated above because it cannot differ.

That is the generalisable part of this result, and it is not specific to
thyroid imaging: a mask-shuffling control is only informative if the shuffle
crosses the unit the label is attached to. If RCAF aggregates to patient level
before scoring — and it reports patient-level AUC — then its 0.9935 → 0.9925
is the expected outcome of a no-op rather than evidence of robustness. Worth
checking against the printed methods, which is one more reason the PDF matters.

**Scope, stated so the claim is not overread.** This fuses at the feature
level, where the mask branch never sees the image, so there is no spatial
alignment to destroy and the measurement isolates label transfer alone. The
localisation term needs pixel-level fusion and new embedding passes; control E
covers that half. A pixel-level replication of RCAF's own architecture has not
been run, and this is not a reproduction of their model.

### What the dataset paper does and does not say

From the MICCAI 2025 ThyroidXL paper, its reviews and the author rebuttal:

- **Annotation.** Three board-certified radiologists; each image independently
  annotated by two (≥5 years' experience), with ~8% of conflicts resolved by a
  third senior reader (≥30 years). Classification labels come from cytology and
  pathology, not from the annotators.
- **Blinding is not stated.** Nothing in the paper, the three reviews or the
  rebuttal says whether annotators could see the pathology result when drawing
  the masks. Supplementary material is listed "Not Submitted" and code "N/A".
  So the mechanism behind control F cannot be settled from the published
  record, which is a reason to ask the authors rather than to speculate.
- **No mask-leakage analysis.** The dataset paper does not raise the
  possibility. One reviewer notes approvingly that, unlike DDTI and TN3K,
  ThyroidXL carries no burned-in caliper marks.
- **One scanner, one hospital.** All images from a Hitachi Aloka Arietta V70 at
  the Vietnam National Hospital of Endocrinology. This bears on the exposure
  result: with a single machine, brightness differences are operator and preset,
  not hardware.
- **The counts here are confirmed.** The authors' rebuttal corrects the patient
  split to 4,093 total, 3,354 train and 739 test — matching what was measured
  from the shipped CSVs, and contradicting the 3,275 printed in the paper. A
  reviewer had caught the same inconsistency.

### E — you cannot ablate the lesion on this cohort

The standard probe for "is the model reading the lesion?" is to paint the ROI
out and re-measure. Run against the frozen-ImageNet probe's 0.7776 baseline,
every version of that move *raised* the score:

| arm | AUC | what the fill leaves behind |
|---|---|---|
| baseline, untouched | 0.7776 | — |
| copy-fill: paste real texture from elsewhere | 0.8190 | a faint seam |
| flat grey fill over the nodule | 0.9146 | a hard contour |
| flat fill of the same shape, moved off the nodule | 0.9283 | contour, lesion intact |
| Telea inpainting | 0.9534 | a radial starburst tracing the mask |
| everything *except* the lesion flattened | 0.9791 | contour plus lesion |
| the mask alone on a black canvas | **0.9957** | nothing but the contour |
| label permutation (harness check) | 0.4931 | — |

The ordering is by how much contour each method leaves, not by how much anatomy
it removes. The decisive row is the third: a flat patch of the nodule's shape
painted at a location that **misses** the nodule (mean IoU 0.053) scores 0.9283,
as high as painting over the nodule itself. The silhouette is the signal, and it
does not matter where you put it — which follows directly from control F.

So control E returns a negative result about method rather than about the model:
**on a dataset whose masks leak, mask-based occlusion measures the mask.** Any
paper reporting that its ROI-ablation "confirmed the model uses the lesion"
needs to show its fill does not draw one. The question control E was built to
ask had to be answered by instruments that never touch a mask (next section),
and the permutation arm at 0.4931 confirms the harness itself is sound.

### What is left once masks are excluded

Control E forced the original question -- how much of the frozen probe's 0.7776
is the lesion? -- onto instruments that never touch a mask. Three of them, all
patient-level grouped CV on the 739 test patients:

| instrument | AUC |
|---|---|
| frozen ImageNet probe, full frames (reference) | 0.7776 |
| **global intensity statistics only** (no shape, no lesion) | **0.6357** |
| brightness of pixels strictly **outside** the nodule mask | **0.6228** |
| frame dimensions, file sizes, frame counts — *no pixel values at all* | 0.5570 |
| frames per patient alone | 0.5197 |

Non-lesion brightness is not a restatement of the lesion. It survives
conditioning on the radiologist: added on top of thermometer-encoded TI-RADS it
gives χ² = 8.49, p = 0.0036, and malignant cases are **8.0 grey levels darker**
in non-lesion tissue (Welch p = 1.0e-06). The direction of the effect is the
part that should worry anyone: the nodule's *absolute* brightness predicts
better (0.6822) than its *gain-invariant contrast* against surrounding tissue
(0.6348), which is backwards from the physiology — hypoechogenicity is defined
relative to parenchyma, so a gain-invariant measure should win if the signal
were echogenicity. It losing points at exposure, preset or gain.

The honest limit on this one: "outside the nodule" still contains thyroid
parenchyma, which can be genuinely abnormal in malignancy. So this establishes
that label-correlated signal exists outside the segmented lesion, not that the
signal is purely an acquisition artefact. Those two remain separable only with
scanner or acquisition metadata the release does not ship.

The probe itself is about half radiologist. It correlates with TI-RADS at
Spearman ρ = 0.532, and within the two adequately powered strata it falls to
0.6024 (TR4) and 0.6015 (TR5) while still adding over TI-RADS (χ² = 7.88,
p = 0.005). So 0.7776 decomposes into morphology a radiologist would also name,
plus a residual of roughly 0.60 that TI-RADS does not capture and that the
non-mask instruments above locate partly in exposure.

## Cohorts

| Role | Cohort | Size | Clinical fields |
|---|---|---|---|
| Train / internal test | ThyroidXL | 11,635 img / 4,093 pts | age, sex, TI-RADS, pathology |
| External 1 | DDTI | ~300–400 cases | age, sex, TI-RADS, + Bethesda |
| External 2 | Stanford AIMI Cine-clip | 167 pts (**only 17 malignant**) | age, sex, ACR TI-RADS, histopath |
| External 3 | Sci Data 2024 (figshare) | 8,508 img / 842 cases | metadata CSV — **fields unverified** |

The clinical vector is fixed at `{age, sex, TI-RADS}` because that is the
**intersection** of fields available in training and in every external cohort.
Reaching for anything richer breaks external validation.

Official ThyroidXL split: train 3,354 pts / 9,541 img · test 739 pts / 2,094 img.
Counted from the shipped CSVs, not from the dataset card: the card's "3,275
train patients" and "11,545 images" do not reconcile with its own 4,093-patient
total, and 9,541 + 2,094 = 11,635. Patient ids do not collide across the two
splits (overlap is exactly 0), so the counts here are the ones to use.

The published record is not self-consistent either, which is worth a line in
any paper citing this dataset: the MICCAI paper says 11,635 images, RLAR says
11,545, and Zhang et al. say 11,554 image–mask pairs, while Zhang et al.'s own
patient splits sum to 4,084 rather than the 4,093 everyone cites.

## Layout

```
src/schema.py      canonical columns, sex/TI-RADS normalisation, validation
src/data.py        cohort loaders, column sniffing, coverage reports
src/splits.py      patient-level StratifiedGroupKFold + overlap assertions
src/metrics.py     bootstrap AUC CIs, DeLong test, ECE, reliability curves
src/baselines.py   M0 / M1 / M2 clinical-only models
scripts/make_synthetic.py   ThyroidXL-shaped synthetic cohort
scripts/run_week1.py        the M0/M1/M2 experiment
```

## Running it

```bash
pip install -r requirements.txt

# Pipeline check on synthetic data (real release is gated on Hugging Face)
python scripts/make_synthetic.py
python scripts/run_week1.py --data data/thyroidxl_synthetic --n-boot 500

# Protocol guards -- run after any change to src/
python scripts/test_guards.py

# Once the real release is downloaded
python scripts/run_week1.py --data data/thyroidxl
```

`scripts/test_guards.py` asserts the 15 properties that stop this project
reproducing the field's mistakes: sex encoding is not silently inverted, CV folds
are patient-disjoint, the overlap guard actually fires, a patient with two
labels is rejected, each config sees only its allowed fields, DeLong on
identical scores gives p=1, and permuted labels give mean AUC 0.5.

> **On control D:** label permutation must be averaged over many permutations,
> not run once. AUC is rank-based and scale-invariant, so after permutation the
> fitted coefficients are near zero but the *ordering* of predictions is still
> fixed by their signs. A single shuffle draws from a wide distribution — we
> measured 0.255 to 0.783 across 25 permutations, mean 0.510. Only the mean is
> pinned to 0.5. Papers that report one shuffle are reporting noise.

> **On the synthetic cohort:** it reproduces ThyroidXL's published *marginals*
> (patient and image counts, 89.2% female, 47.8% prevalence), but the
> *associations* between variables are assumptions written by hand in
> `make_synthetic.py`. Synthetic runs validate the code, never the science.
> Outputs are stamped `SYNTHETIC` so they cannot be mistaken for findings.

## Adapting the loader to the real release

The ThyroidXL column names have not been inspected (gated repo). On first
download:

```python
import pandas as pd
from src.data import sniff_columns
raw = pd.read_csv("data/thyroidxl/train.csv")
print(sniff_columns(raw))     # proposes canonical -> source mapping
```

Eyeball the proposal, then hard-code it. Two things to verify on day one:

1. Whether the "text" modality on the dataset card is report text or just the
   metadata CSV. **Real report text would upgrade this project substantially** —
   add a vision-language branch and it becomes comparable to ThyroFusion/TTM-Net.
2. Whether nodule size is present. If yes, add it — but confirm DDTI and
   Stanford have it too, or external validation breaks.

## Hardware and Kaggle GPU

Local `torch` is CPU-only. M0–M2 are tabular and run in seconds. M3–M6 need an
EfficientNet-B4 over ~9.5k images, so they run on Kaggle's GPU runtime.

```bash
python scripts/kaggle_push.py             # push and poll until done
python scripts/kaggle_push.py --status    # status only
python scripts/kaggle_push.py --pull      # fetch output to outputs/kaggle/
```

Kernel: `choudhary15/dex-thyroid-train` (private, GPU + internet enabled).

`kaggle/run_kaggle.py` clones this repo rather than carrying pasted notebook
cells, so every run is reproducible from a commit SHA. Set `DEX_COMMIT` to pin
one. It writes `outputs/run_manifest.json` recording the GPU model, VRAM and
torch/CUDA versions — a result without its runtime is not reproducible, and a
GPU kernel that silently fell back to CPU otherwise just looks slow.

Stages: `week1` (tabular, verifies the whole chain on Kaggle) and `image`
(M3–M6, **refuses to run without a visible GPU**).

### Getting ThyroidXL onto Kaggle

The kernel prefers an attached Kaggle Dataset and falls back to the synthetic
cohort. Two ways to supply the real data:

1. **Upload as a private Kaggle Dataset** (recommended). Download from Hugging
   Face locally, then:
   ```bash
   kaggle datasets init -p data/thyroidxl
   # edit data/thyroidxl/dataset-metadata.json -> slug "thyroidxl"
   kaggle datasets create -p data/thyroidxl --dir-mode zip
   ```
   Then add `"choudhary15/thyroidxl"` to `dataset_sources` in
   `kaggle/kernel-metadata.json`.

2. **Download in-kernel from Hugging Face.** ThyroidXL is gated, so store your
   HF token as a Kaggle Secret (Add-ons → Secrets) rather than putting it in
   code, and read it with `UserSecretsClient`.

Keep the dataset **private** either way: you accepted ThyroidXL's terms as an
individual, and re-publishing it would likely breach them.

> Kaggle free GPU quota is ~30 h/week, and a session is capped at 12 h. Budget
> M3–M6 × 5 seeds accordingly, and checkpoint so a timeout is resumable.

## Comparison targets

The right-hand column is the point of this table: most of what this repo has
been benchmarking itself against has never been read.

| Paper | Venue | ThyroidXL result | Read? |
|---|---|---|---|
| RCAF | *Sci Rep* 2026, doi 10.1038/s41598-026-61342-8 | ROC-AUC 0.9935, PR-AUC 0.9939 | **no — paywalled, 3 routes failed** |
| RCAF, evaluated independently | Zhang et al., arXiv 2610.29738, Tab. 1 | **79.41 AUC / 62.92 BACC** | yes |
| TU1.0 / Oracle radiomics | via Zhang et al., Tab. 1 | **99.21 / 98.90 — require GT masks at inference** | via Zhang et al. |
| Direct black-box classifier, image only | via Zhang et al., Tab. 1 | 94.98 | via Zhang et al. |
| Clinical-dictionary radiomic bottleneck | Zhang et al., arXiv 2610.29738 | 94.77 AUC, image-only at inference | yes |
| Seg-first radiomics, predicted masks | via Zhang et al., Tab. 1 | 87.41 | via Zhang et al. |
| RLAR | Salama et al., arXiv 2603.21095 | 5-class TI-RADS F1 0.6267; **no malignancy AUC** | yes |
| Calibration study, TN5000 → ThyroidXL | *J Imaging Inform Med* 2026, doi 10.1007/s10278-026-02460-7 | external AUROC 0.8464, specificity 0.1736 | abstract only |
| TAZD-Net | Discover AI 2026, doi 10.1007/s44163-026-02434-2 | patient AUROC 0.9576, Dice 0.8825 | **no — Springer paywall** |
| Bijlani (preprint) | Zenodo 2026 | image 0.921 → +TI-RADS 0.965 | not checked |

Two things to carry forward. **No paper on this benchmark reports a TI-RADS
diagnostic baseline** — verified across the four read in full — so M0's 0.9287
fills a real hole; RLAR predicts TI-RADS as an output, which is a different
thing. And **nothing transports for anyone**: RLAR's zero-shot F1 falls from
0.56–0.63 in-domain to 0.25–0.39 on Stanford AIMI, and the calibration study
transports at AUROC 0.8464 with specificity near 0.17. Gap 5 is a field-level
limitation, not a defect peculiar to this project.
