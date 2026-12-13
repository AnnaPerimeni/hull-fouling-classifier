# Hull Fouling Classifier

A small machine-learning project that looks at an underwater photo of a ship hull and estimates whether **macrofouling** (barnacles, mussels, tubeworms and similar hard growth) is present.

I built it alone as a learning project in computer vision and transfer learning. It is a **screening aid for a human inspector, not an inspection tool**, and it is not ready for real operational use (see [Limitations](#limitations)).


## What it does

- **Input:** one underwater hull photo (512x512 jpg).
- **Output:** a fouling score from 0 to 1 and a plain verdict: "Macrofouling likely: worth a human check" or "No macrofouling detected".
- **Task:** binary. The label is "no macrofouling" (SLoF 0) vs "some macrofouling" (SLoF 1 or 2).

## Data

Images and annotations: Evelyn Mannix, "Automating the assessment of biofouling in images and video footage", figshare (version 5), https://doi.org/10.6084/m9.figshare.26537158. Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Related paper: Mannix et al. (2021), Scientific Reports, https://doi.org/10.1038/s41598-021-81011-2.

- 10,263 images from 308 vessels, with SLoF labels (0 = no macrofouling, slime allowed; 1 = patchy, 1-15% cover; 2 = heavy, 16-100% cover).
- **Changes made to the data:** no image files were modified or redistributed. Images are resized in memory to the model's input size when features are extracted.
- The dataset is **not included in this repository**. Download it from the link above and put it in `data/raw/melbourne/`.

## Method

1. **Explore and audit** the data (corrupt files, dark or flat images, near-duplicate photos).
2. **Split by vessel**, so photos of the same ship never appear in both training and evaluation. Splits: train 8,042 / validation 1,380 / test 841 photos. The test set is the dataset's own validation split.
3. **Extract features** with a frozen pretrained model (compared ResNet18 and DINOv2 small, `vit_small_patch14_dinov2.lvd142m` via `timm`).
4. **Train a logistic regression** on those features (standardised, class-weighted, `C = 0.003`).
5. **Pick the decision threshold (0.4) on validation data only**, then run the test set **once**.
6. **Error analysis** and a small Gradio demo.

## Results

Model selection used the validation set (average precision, AP):

| Features | AP (validation) |
|---|---|
| ResNet18 | 0.604 |
| DINOv2 small | 0.677 |

Final model (DINOv2 small + logistic regression, threshold 0.4), evaluated once on the held-out test set:

| Test subset | Photos | AP | Precision | Recall |
|---|---|---|---|---|
| All test photos | 841 | 0.878 | 0.647 | 0.888 |
| Vessels never seen in training | 791 | 0.883 | 0.654 | 0.884 |

Confusion matrix (all 841 photos; rows = truth, columns = prediction):

| | Predicted clean | Predicted fouled |
|---|---|---|
| **Truly clean** | 326 | 168 |
| **Truly fouled** | 39 | 308 |

For context, the dataset authors report DINOv2-based models at roughly 0.91-0.93 AP. I have not verified that their setup is identical to mine, so I don't claim a like-for-like comparison.

The threshold of 0.4 favours recall (catching fouling) over precision. Lowering it to 0.3 gave recall 0.90 at precision 0.39 on validation; raising it to 0.7 gave recall 0.65 at precision 0.64.

### Where it fails

- **Missed fouling:** most of the misses were patchy fouling (SLoF 1) in murky or dark water. An example from the demo: a tunnel thruster grating with small patches scored 0.38, just under the 0.4 threshold, so it was missed.
- **False alarms:** textured or speckled paint and sea chest gratings are often flagged as fouling. Some of these labels are debatable.

## Limitations

- **Binary only.** It does not separate patchy from heavy fouling, and it does not segment where the fouling is.
- **One test run.** The test set was used once, after all choices were fixed. There are no repeated runs or confidence intervals.
- **Subjective labels.** SLoF labels are human judgements, and SLoF 0 can include slime.
- **AP is not comparable across sets.** The test set is 41% fouled and the validation set 24%, and AP depends on that share.
- **Limited coverage.** Mostly one data source, specific camera setups and niche areas. Performance on other ships, cameras or water conditions is unknown.
- **No fuel, cleaning or growth prediction.** This project only classifies photos.
- **Not for operational decisions.** Do not use it to decide whether a hull needs cleaning.

## Project structure

```
hull-fouling-classifier/
  notebooks/
    00_setup        environment check
    01_explore      what the data contains
    02_split        vessel-grouped train/val/test split
    03_baseline     ResNet18 vs DINOv2 comparison
    04_errors       error analysis and threshold choice
    05_final_test   single test run, saves the model
    App_Test        launches the demo
  scripts/          audit and split helper scripts
  app.py            Gradio demo
  data/             NOT in the repo (download separately)
  models/           NOT in the repo (created by 05_final_test)
```

## How to run

1. Install: `pip install torch torchvision timm scikit-learn pandas joblib gradio`
2. Download the dataset (link above) into `data/raw/melbourne/`.
3. Run the notebooks in order, `01_explore` to `05_final_test`. The last one saves `models/fouling_logreg.joblib`.
4. Start the demo: in a notebook cell, run `%run ../app.py`, then open the local address it prints.

## Licence and credit

Code: add the licence of your choice (for example MIT) as a `LICENSE` file.
Data: CC BY 4.0, credited to Evelyn Mannix as above.
Pretrained model: DINOv2 (Meta AI), Apache 2.0.

