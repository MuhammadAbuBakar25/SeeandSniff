# See & Sniff: Learning Visuo-Olfactory Representations

<h3 align="center">ECCV 2026 (Oral)</h3>

The official Pytorch implementation for "See & Sniff: Learning Visuo-Olfactory Representations"
<br> [Seongyu Kim](https://seongyukim.github.io/), [Seungwoo Lee](https://sswwoo.github.io/), [Hyeonggon Ryu](https://sites.google.com/view/mmmi-hufs/members/pi?authuser=0), [Joon Son Chung](https://mm.kaist.ac.kr/joon/), [Arda Senocak](https://ardasnck.github.io/)

<p align="center">
  <a href="https://mm.kaist.ac.kr/projects/SeeandSniff/"><img src="https://img.shields.io/badge/See&Sniff-Project_Page-blue" alt="Project Page"></a>&nbsp;
  <a href="https://arxiv.org/abs/2606.27307"><img src="https://img.shields.io/badge/arXiv-2606.27307-b31b1b.svg" alt="arXiv"></a>&nbsp;
  <a href="https://huggingface.co/sswwoo/SeeandSniff/tree/main"><img src="https://img.shields.io/badge/Dataset-HuggingFace-yellow" alt="Dataset"></a>
</p>

---

<p align="center">
  <img src="assets/Teaser.jpg" alt="See & Sniff teaser" width="100%">
</p>

---

## 1. Environment

```bash
# Create and activate conda environment
conda create -n seeandsniff python=3.10 -y
conda activate seeandsniff

# Install PyTorch
# The command below uses CUDA 11.8. Adjust the version according to your CUDA driver.
pip install torch==2.7.1+cu118 torchvision==0.22.1+cu118 torchaudio==2.7.1+cu118 --index-url https://download.pytorch.org/whl/cu118

# Install the remaining dependencies
pip install -r requirements.txt
```

## 2. Data Preparation

For dataset preparation and directory structure, please refer to [`datasets/README.md`](datasets/README.md).


## 3. Evaluation

#### Checkpoints
<table border="1">
  <tr>
    <td><b>Model</b></td>
    <td><b>Checkpoint</b></td>
  </tr>
  <tr>
    <td><code>Global-CLIP</code></td>
    <td><a href="https://huggingface.co/sswwoo/SeeandSniff/resolve/main/ckpt/Global-CLIP.pth">Global-CLIP.pth</a></td>
  </tr>
  <tr>
    <td><code>Ours-Global</code></td>
    <td><a href="https://huggingface.co/sswwoo/SeeandSniff/resolve/main/ckpt/Ours-Global.pth">Ours-Global.pth</a></td>
  </tr>
  <tr>
    <td><code>Ours-Local</code></td>
    <td><a href="https://huggingface.co/sswwoo/SeeandSniff/resolve/main/ckpt/Ours-Local.pth">Ours-Local.pth</a></td>
  </tr>
  <tr>
    <td><code>See & Sniff</code></td>
    <td><a href="https://huggingface.co/sswwoo/SeeandSniff/resolve/main/ckpt/SeeandSniff.pth">SeeandSniff.pth</a></td>
  </tr>
</table>


Place pretrained checkpoints under `outputs/` (e.g. `outputs/SeeandSniff.pth`). Each evaluation script reads training-time hyperparameters from the matching `--config` YAML, so configs and checkpoints must be paired (e.g. `outputs/Ours-Local.pth` ↔ `configs/Ours-Local.yaml`).

#### Smell Classification (Linear Probing)
```bash
bash scripts/linear_probing.sh
```

#### Smell Localization (mAP / mIoU)
```bash
bash scripts/localization.sh
```

#### Interactive Localization (IIoU)
```bash
bash scripts/localization_iiou.sh
```

## 4. Training
Clone the [DINOv3 repo](https://github.com/facebookresearch/dinov3?tab=readme-ov-file) into `ext_repos/dinov3/` and place the `dinov3_vits16_pretrain_lvd1689m-08c60483.pth` checkpoint under `ext_repos/dinov3/ckpt_dinov3/` (access to the weights must be requested from Meta; the folder must not be empty when training starts).
```bash
bash scripts/train.sh
```

Checkpoints, args, and logs are written to `outputs/<experiment_name>/`.

---

# Reproduction and analysis in this fork

This fork adds three Kaggle notebooks that retrain, analyse and visualise See & Sniff. Nothing in the model code is changed. All numbers below come from the saved notebook outputs.

| Notebook | What it does |
|---|---|
| `SeeandSniff_Training_Clean.ipynb` | Retrains See & Sniff from scratch with the official `configs/SeeandSniff.yaml` (500 epochs) and plots the training curves |
| `updated-failure-analysis.ipynb` | Inference only: loads the **official** checkpoint, finds which test images fail, saves one heatmap per image |
| `latest-tsne-claude.ipynb` | t-SNE of smell tokens before and after pooling, plus silhouette scores |

## 5. Data availability

Images are downloaded from the URLs in `datasets/*_urls.json`. Some URLs are dead, so the splits are incomplete. The exact counts depend on the day the download is run.

| Split | Official | Downloaded (training run) | Downloaded (failure analysis run) |
|---|---|---|---|
| Train images | 14,845 | 13,931 (914 missing) | not downloaded (not needed) |
| Test images | 1,000 | 913 (87 missing) | 907 (93 missing) |
| Test masks | 1,000 | 1,000 | 1,000 |

* The training run kept **50 ingredients**, with 182 to 563 train images per ingredient, after filtering the metadata to the images that exist (`metadata/*_metadata_filtered.json`).
* The most frequent failing hosts are `png.pngtree.com`, `media.istockphoto.com`, `www.wikihow.com`, `www.publicdomainpictures.net` and `thumbs.dreamstime.com`.
* Missing files are written to `results/missing_images.csv` (path + URL). The official form for requesting them is described in `datasets/README.md`, section 1.4.
* Because of the missing images, the results below are **not exactly comparable** with the paper, which uses all 1,000 test images.

## 6. Results

Vision→smell (V→S) and smell→vision (S→V) retrieval, Recall@1.

| Model | Test images used | V→S R@1 | S→V R@1 |
|---|---|---|---|
| Paper, See & Sniff | 1,000 | 63.20 | 56.14 |
| Official checkpoint (inference, this fork) | 907 | 62.84 | – |
| **Retrained in this fork (epoch 499)** | 913 | **57.06** | **53.65** |

Official checkpoint, V→S Recall@1 / 5 / 10 on 907 images: **62.84 / 87.43 / 91.73** (paper, W=50: 63.20 / 87.40 / 91.90). The true ingredient is within the top-5 ingredients for 92.61% of images.

### Retraining details
* Config: `configs/SeeandSniff.yaml`, DINOv3 ViT-S/16 (frozen) + residual-MLP smell encoder, spatial tokens, local loss, max pooling, temperature 0.07, lr 5e-5, batch size 64, 500 epochs, seed 30.
* Changes made only for Kaggle: `use_wandb: false`, `num_workers: 8 -> 4`, `save_freq: 5 -> 25`, and the metadata files replaced by the filtered versions.
* Hardware: one Tesla T4 (`--gpu 0`). Total time 2 h 20 min 33 s. Final training loss 0.7737.
* The **last epoch (499)** is reported. No checkpoint was picked by looking at test accuracy. The curves are flat at the end (V→S R@1 between 56.96 and 57.17 over epochs 480 to 499).
* The retrained model is about 5.8 points below the official checkpoint on V→S R@1 (57.06 vs 62.84). The setup differences that may contribute are: 914 train images missing (6.2%), 87 test images missing, a different seed or hardware, and the paper's checkpoint-selection rule (see below). We have not tested which of these matters.

### Checkpoint selection used in the paper
The official README states that, among checkpoints whose S→V R@1 is within 0.5 points of the run's best, the one with the highest V→S R@1 is reported. This uses test-set scores for selection. Our retraining reports the last epoch instead, so the two are not selected the same way.

## 7. Failure analysis (official checkpoint)

`updated-failure-analysis.ipynb` predicts the ingredient of every available test image, using the top-1 ingredient from the best-matching smell window, the same rule as the official Recall@1.

* 907 images evaluated: **570 correct (62.84%)**, **337 wrong (37.16%)**.
* Output folders: `correct/`, `wrong/`, `heatmaps/correct/`, `heatmaps/wrong/`, plus CSV tables (per image, per ingredient, confusions) and `summary.txt`.
* Heatmaps follow the recipe of `evaluation/localization/eval_semseg.py`: L2-normalised patch tokens times the L2-normalised smell feature, min-max normalised, bilinear resize.
* Hardest ingredients (accuracy on about 15 to 19 test images each): kiwi 0%, mint 0%, brussel_sprouts 5.3%, mango 5.6%, avocado 5.9%, angelica 13.3%, cashew 16.7%, peanuts 22.2%.
* Most frequent confusions (true -> predicted, count): tomato -> mandarin_orange 12, brussel_sprouts -> asparagus 10, kiwi -> mustard 10, avocado -> pear 9, cabbage -> tomato 9, mango -> chamomile 9, strawberry -> apple 9.

## 8. Representation analysis (t-SNE)

`latest-tsne-claude.ipynb` uses the saved representations of the official checkpoint on the SmellNet test windows: 1,083 windows x 50 tokens x 384 dimensions. t-SNE (perplexity 30, cosine-equivalent on L2-normalised vectors) is run on all 54,150 tokens plus the 1,083 pooled vectors together.

* Pooled vector = L2-normalised mean of the 50 tokens (maximum difference 7.5e-08).
* Mean cosine between a token and its own pooled vector: 0.898 (minimum 0.036). The first and last time steps are the least similar (about 0.87).
* Silhouette score (cosine) by ingredient: windows 0.169, tokens 0.138 +/- 0.007 (five runs of 1,083 random tokens, to match the number of windows). The 6,000-point token sample gives 0.143.
* Reading: pooling gives slightly better ingredient separation than single tokens, but both scores are low, so ingredients overlap strongly in smell space.

## 9. Reproducing

```bash
# training
bash scripts/train.sh
# failure analysis (inference only)
python analyze_failures.py --ckpt outputs/SeeandSniff.pth --config configs/SeeandSniff.yaml --out results/official
```
The Kaggle notebooks run these steps end to end (GPU on, Internet on). Never put a Hugging Face token in a notebook that you share; use Kaggle Secrets.

## 10. Citation

If you find this work useful, please cite it as:

```bibtex
@inproceedings{kim2026seeandsniff,
  author    = {Seongyu Kim and Seungwoo Lee and Hyeonggon Ryu and Joon Son Chung and Arda Senocak},
  title     = {See \& Sniff: Learning Visuo-Olfactory Representations},
  booktitle = {European Conference on Computer Vision},
  year      = {2026},
}
```

## 11. Acknowledgments

This work builds upon the olfactory dataset from [SmellNet](https://github.com/MIT-MI/SmellNet) (ICLR 2026). We thank the authors for their excellent work.
