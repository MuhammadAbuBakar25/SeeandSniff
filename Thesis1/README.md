# Thesis-I: See & Sniff training, failure analysis and representation check
 
Muhammad Abu Bakar (MSDS25052), supervisor Dr. Mohsen Ali.
 
The base code is the authors' (this repository is a fork of kaistmm/SeeandSniff). I ran the authors' code for training and evaluation. The notebooks and result files in this folder are mine.
 
## Files in this folder
| File | What it is |
|---|---|
| SeeandSniff_Training_Clean.ipynb | Full 500-epoch training with the official config, training curves, localization evaluation (mAP / mIoU, IIoU) |
| updated-failure analysis.ipynb | Failure analysis of the official checkpoint (inference only) |
| results.csv | One row per test image (912 images): true, pred, rank, scores, margin, smell similarity |
| per_ingredient_accuracy.csv | Accuracy for each of the 50 ingredients |
| latest-tsne-claude.ipynb | Check of the smell encoder before pooling: token vs pooled cosine, silhouette, t-SNE |
 
Checkpoint, heatmap zips and other large files: https://huggingface.co/ABUBAKAR26/seeandsniff-ckpt
 
## Setup (from the training notebook)
- Hardware: 1x Tesla T4 (Kaggle)
- Config: 500 epochs, batch size 64, AdamW, weight decay 0.05, learning rate 5e-5 with cosine schedule, temperature 0.07, seed 30
- Data: 13,931 of 14,845 train images and 913 of 1,000 test images could be downloaded (dead links); the failure analysis in results.csv covers 912 test images
- Result: Vision->Smell R@1 57.06, Smell->Vision R@1 53.65 (paper: 63.20 / 56.14)
 
## Results of the official checkpoint (results.csv, 912 images)
- Top-1: 62.94% (574 correct, 338 wrong)
- True smell in the top 5: 92.65%
- Most frequent confusions: tomato -> mandarin orange (12), kiwi -> mustard (10), brussels sprouts -> asparagus (10)
 
## Representation check (latest-tsne-claude.ipynb)
- Mean cosine between a token and its pooled vector: 0.898
- Silhouette: tokens 0.138, pooled windows 0.169
 
## How to reproduce
1. Training: open SeeandSniff_Training_Clean.ipynb in Kaggle (GPU T4) and run all cells. It clones this repository, downloads the data, trains and evaluates. A Hugging Face write token is needed only for the upload cell.
2. Failure analysis: open updated-failure analysis.ipynb in Kaggle and run all cells. Compare the output with results.csv.
3. Representation check: run latest-tsne-claude.ipynb on the saved smell representations.
 
## Note on the saved notebook output
The saved output of the failure-analysis notebook is from an earlier run (907 test images, 337 wrong). results.csv is from a later run on 912 images (338 wrong). Both use the same official checkpoint.
 
