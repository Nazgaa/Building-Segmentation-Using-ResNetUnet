# Building segmentation from aerial imagery

Pixel-level building detection with a U-Net (ImageNet-pretrained ResNet18 encoder) on the
[Inria Aerial Image Labeling dataset](https://project.inria.fr/aerialimagelabeling). The project started as a competition task.

## Method
- Random 256×256 crops with flips, rotations and colour jitter
- Binary cross-entropy + Dice loss, AdamW with cosine schedule
- Overlapping sliding-window inference with flip test-time augmentation
- Checkpoint and threshold selected on validation tiles, separate from the test tiles

## Results
| City | Used in training | Test IoU (tiles 1–5) |
|---|---|---|
| Austin | yes | 0.769 |
| Chicago | yes | 0.703 |
| Vienna | yes | 0.777 |
| Kitsap County | no | 0.549 |
| West Tyrol | no | 0.549 |

Threshold 0.5, selected on validation tiles (validation IoU 0.697).

The mean of the city scores is **0.750 on seen cities** and **0.549 on unseen cities**. The model loses a lot of accuracy on places it has not trained on, so generalization to new cities is its main limitation.

### Examples
Vienna (seen during training):

![Vienna prediction](Example%20pictures/example_vienna.png)

Kitsap County (unseen):

![Kitsap prediction](Example%20pictures/example_kitsap.png)

## Run it
1. `pip install -r requirements.txt`
2. The notebook downloads the tiles it needs (roughly 3.5 GB) from an unofficial Hugging Face copy. The official source is the [Inria project page](https://project.inria.fr/aerialimagelabeling).
3. Run all cells in `building_segmentation.ipynb` (a GPU is recommended).


