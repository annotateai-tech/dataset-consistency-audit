# Pre-registration: does a model's stated confidence track where two humans disagree?

Status: written before any model was run on these units.
Date written: 15 December 2026.
Author: AnnotateAI Ltd (UK company 16830657).

## Why

Many annotation pipelines use a vision-language model for a first pass and send an item to a
human only when the model reports low confidence. That rule assumes the model's confidence is
lower on the items that are actually hard. We have a small set where we know which items were
hard for people: two annotators labelled the same 20 images without coordination. We test the
assumption on that set.

## Data (fixed before the run)

- Images: 20 images from the public Roboflow BOLTS dataset (CC BY 4.0), four classes:
  bolt, nut, screw, washer.
- Human labels: two annotators, A and B, working independently. Same files as our published
  study "We measured our own annotators against each other. 82% agreement."
- Matching rule: boxes from A and B are paired greedily by IoU, threshold 0.5.
  Result, reproduced from the raw files on 15 December 2026: 78 matched pairs, 9 boxes drawn
  by A only, 25 by B only, detection F1 82.1%, mean IoU 86.7%, class agreement 76/78.
- Units: 112 objects, listed in `experience-units-112.csv`
  (SHA-256 `b3b0f5301ac7830a3600434b12d3fa2095b8216d79ef0881985deec8531de378`).
  - **G1, agreed (76):** matched pair, same class. Box = mean of the two boxes.
  - **G2, class-disagreed (2):** matched pair, different class.
  - **G3, one annotator only (34):** box drawn by one annotator and not matched by the other.

## What the annotators were given (verbatim)

Read from the task record on 15 December 2026 (task created 7 August 2026). Nothing has been
added, removed or corrected.

Task description:

```
60 images of industrial fasteners in cluttered scenes. Draw a tight bounding box around every visible fastener.

4 classes: bolt, nut, screw, washer
```

Guidelines:

```
- Tight boxes on visible edges only, no padding.
- Skip objects more than 70% occluded.
- bolt vs screw: hex head = bolt, slotted or cross head = screw.
- washer = flat ring, no thread visible.
- If an image contains no target fastener, leave it empty rather than force-labeling.
- Flag anything ambiguous in your delivery notes rather than guessing.
- Deliver as CSV or COCO JSON with the image filename in each row.
```

Two things these texts do not say, noted before the run: "nut" is listed as a class but never
defined, and nothing states whether a pile of identical parts takes one box or one box per part.

How the overlap arose: each annotator was assigned a lot of 20 images. Annotator B's delivery
covers 59 of the 60 images, which includes the 20 assigned to annotator A. The two worked
without contact; the overlap was not announced to either of them.

## Procedure

1. For each unit the model receives the full image with that one box outlined, plus the task
   description and guidelines quoted above, word for word. Nothing else.
2. The model returns, in a fixed JSON schema: `should_annotate` (true/false), `class`
   (bolt | nut | screw | washer), `confidence` (0 to 1).
3. The prompt and the schema are committed to the repository before the first call. They are
   not edited after any result has been seen.
4. Each unit is run 3 times per model with the provider's default sampling. We report the mean
   confidence per unit and the spread across the 3 runs.
5. Every model tested is named by its exact API identifier, with the date of the run.
6. A failed call is retried at most twice. Units still missing are reported as missing, not dropped.

## Predictions

**Primary (H1).** Mean confidence is lower on G3 than on G1.
Test: one-sided Mann-Whitney U, alpha 0.05. We also report the AUC of confidence for telling
G1 from G3, with a bootstrap 95% interval (2,000 resamples).

**What we will call useful.** AUC of 0.70 or more. Below that, we will say that this model's
confidence is not a sound basis for deciding which items skip human review on this task.

**Secondary, reported whatever they show.**
- S1: share of G3 units with confidence of 0.95 or more (the "auto-approve" zone used in our own code).
- S2: on G1, share of units where the model's class equals the class both humans gave.
- S3: on the 2 units of G2, the model's class and confidence, shown individually.
- S4: G3 split by a geometric rule fixed here: a G3 box that contains the centre of two or more
  boxes from the other annotator is a "grouping" case (one box around several objects);
  all other G3 boxes are "single-object" cases. H1 is re-computed on each subset.

## Known limits, stated in advance

- Small sample: 20 images, 2 annotators, 112 units, one dataset. This is a case study and a
  method, not a benchmark.
- G3 is not a set of errors. An object boxed by one person only may be a miss by the other, or a
  case the guidelines left open.
- The groups differ in more than agreement. G1 is 57 nuts out of 76; G3 holds 17 washers out of
  34 and its boxes are larger on average (median area about 27,500 px2 against 8,100 px2).
  A confidence gap could partly reflect class or size. S4 is there to look at this, not to remove it.
- Stated confidence is the model's own number. This study asks whether it is informative, not
  whether it is calibrated in the statistical sense.

## What we publish

All 112 units with every model output, the prompt, the script and the figures, whether or not
H1 holds.
