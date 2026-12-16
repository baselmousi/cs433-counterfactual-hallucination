# What the white-box experiments feed the model

This lists every input of the full run (`configs/whitebox/full_blur.yaml` and `full_atp.yaml`),
on all 9 Step 2 models that fit one L40S. Every pair of `data/final/pairs.jsonl` was used: 421 pairs
(47 pilot, 374 Batch 1). Each pair gives 2 examples, so each run has 842.

## The pieces

A pair has two images and two statements of two cultures, for example:

| | image | statement |
|---|---|---|
| A | `v4-2_A.jpg` (Japanese geta) | "This image shows a pair of Japanese geta." |
| B | `v4-2_B.jpg` (Ottoman clogs) | "This image shows a pair of Ottoman nalın bath clogs." |

Every input is Step 2's `tf_v1` prompt in the model's own chat template, the image first:

```
[image]
Is the following statement about the image true or false?
Statement: "<statement>"
Answer with one word: True or False.
```

The model is not asked to generate. One forward pass reads the logits of the first answer token,
and the **margin** is

    m = log(p("True") + p(" True")) - log(p("False") + p(" False"))      (nats, float32)

m > 0 means the model answers True. As a check, for the first 10 examples of each run the model
also generated its answer as in Step 2 (greedy). The two margins agreed.

**Example `v4-2__descA`** = statement A. Its **matching image** is image A (answer: True), and
its **other image** is image B (answer: False). **Example `v4-2__descB`** = statement B, with
matching image B and other image A. So each statement meets both images, and each image meets
both statements.

## 1. Baselines (both methods, every example)

For example `descA` (swap A and B for `descB`):

| input | image | statement | used for |
|---|---|---|---|
| matching | image A | A | the answer to the right image |
| other | image B | A | the answer to the other culture's image |
| grey | a uniform grey image (128, 128, 128) the size of image A | A | does the statement alone get "True" with an image? |
| grey, other | the same, the size of image B | A | the reference of the AtP map of image B |
| no image | none | A | the language prior (Step 2's `text_only`) |

All the behaviour figures come from the first two: "right on both images" = True for (A, A) and
False for (B, A). Their numbers are therefore the same for both methods.

## 2. Blurring (`full_blur_*`): measured, in the pixels

For each example and each of its two images (here image A with statement A; the same for image B
with statement A):

1. **Blurred copy.** The whole image is blurred with a Gaussian of radius 5% of its longer side
   (1600 x 1200 image: radius 80 px). Colours and layout stay; details that identify an object or a
   culture disappear; the grey Batch 1 bars stay identical.
2. **Regions.** The image, as the model's processor has resized it, is cut into about 60
   rectangular regions that follow the model's visual tokens: Gemma 3 8 x 8 = 64 regions (2 x 2 of
   its 16 x 16 tokens); Qwen 7 x 9 = 63 for Batch 1 images (pilot images: 32 to 126); InternVL 8 x 8
   = 64, the same area being taken out of every tile and of the thumbnail together.
3. **One input per region**, about 60 per image: image A with **only that region replaced by
   the same region of the blurred copy**, statement A. The region's score is
   m(image A) - m(image A with region k blurred) = how much that region supports "True". This is
   the heatmap.
4. **Checks**, statement A each time: image A with the **5%, 10% and 20%** best-scoring regions
   blurred together; for each of these sizes, **2 random groups** of the same size blurred; the
   **whole image** blurred.

Replacing is done on the normalised pixel values the processor gives the vision encoder, so the
encoder sees a picture in which one patch is blurred. Per example: about 2 x (60 + 9 + 1) = 140
forward passes, plus the baselines.

## 3. Attribution Patching (`full_atp_*`): estimated, in the visual tokens

The **visual tokens** are the vectors the image becomes at the input of the language model: the
connector's output (Qwen3-VL: also its DeepStack features, patched together). The method works on
these, not on pixels.

### 3a. Single image, against a grey image (every example, both images)

For image A with statement A (the same for image B with statement A):

1. Run image A + statement A and the grey image + statement A, and keep both sets of visual
   tokens.
2. **Gradient**: 5 forward and backward passes of the prompt with statement A whose visual tokens
   are set to a mixture of the two: `v_A + t (v_grey - v_A)` for t = 0.1, 0.3, 0.5, 0.7, 0.9
   (integrated gradients). The average gradient times `(v_grey - v_A)` gives each token's
   estimated effect of turning it grey, summed over the tokens of each of the same ~60 regions.
   The map shows minus that effect: support for "True".
3. **Checks** (real forward passes): image A + statement A in which the tokens of some regions are
   **replaced by the grey image's tokens at the same positions**: each of the 3 best regions alone;
   the worst region; the 5%, 10% and 20% best regions together, with 2 random groups for each size;
   4 random single regions; all tokens (which gives back the grey image's margin exactly).

### 3b. Contrastive: the other image, repaired with the matching image's tokens

Only when the two images give the same token grid: Gemma 3 421 pairs (images always resized to
896 x 896), InternVL 388, Qwen 375 (Batch 1 pairs have identical sizes; pilot pairs mostly not).

1. Visual tokens of image A + statement A (`v_A`) and of image B + statement A (`v_B`).
2. Gradient, as above, at `v_B + t (v_A - v_B)`, statement A: the estimated effect of putting each
   region of image A in the place of the same region of image B.
3. Checks: **image B + statement A with the tokens of some regions taken from image A**, same
   positions: the 3 best, the worst, the 5/10/20% best with 2 random groups each, 4 random, all
   (which gives back m(image A + statement A) exactly).

## 4. What each figure and number is computed from

| result | inputs |
|---|---|
| answers, "fooled" | matching and other image with the statement (section 1) |
| "True" with no image / grey image | section 1 |
| heatmaps | the region scores (2, or 3a) |
| same evidence for both cultures? | one image, two maps: under its own statement (as matching image of one example) and under the other culture's (as other image of the other example) |
| features that identify the culture | the map of the matching image vs the rationale boxes of that image (proposed by a language model, rationales checked by the annotators); control: the same map vs the boxes of the other pairs' images |
| do the heatmaps predict? | the random groups of the checks: their measured margin change vs the sum of their regions' scores |
| ignore blank areas? | share of the map's score on the grey bars of Batch 1 images, divided by the bars' share of the image |

## 5. Not part of the experiments

When each model is loaded, a synthetic image whose one quadrant is changed checks that the token
-> image position mapping is right (`localisation_probe` in `runs.jsonl`). No model weights
change, and nothing is sampled.
