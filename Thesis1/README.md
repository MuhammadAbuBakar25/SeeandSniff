# Thesis-I: See & Sniff failure analysis

Muhammad Abu Bakar (MSDS25052), supervisor Dr. Mohsen Ali.

The base code is the authors' (this repository is a fork of kaistmm/SeeandSniff). I ran the authors' code for training and evaluation. The analysis notebook and result files in this folder are mine.

## Files in this folder
- updated-failure analysis.ipynb: failure analysis of the official checkpoint (inference only)
- results.csv: one row per test image (912 images)
- per_ingredient_accuracy.csv: accuracy for each of the 50 ingredients

## Other files
- Checkpoint, heatmap zips and large files: https://huggingface.co/ABUBAKAR26/seeandsniff-ckpt

## Setup used
- Hardware: 1x Tesla T4 (Kaggle)
- Training: 500 epochs, batch 64, AdamW (weight decay 0.05), learning rate 5e-5 with cosine schedule, temperature 0.07, seed 30 (about 5 h 20 min)
- Test images: 912 of the 1,000 test images were available (the rest are dead links)

## Results (official checkpoint, 912 images)
- Top-1: 62.94% (574 correct, 338 wrong)
- True smell in the top 5: 92.65%
- Most frequent confusions: tomato -> mandarin orange (12), kiwi -> mustard (10), brussels sprouts -> asparagus (10)

## How to reproduce
1. Open updated-failure analysis.ipynb in Kaggle (GPU not required for inference).
2. Run all cells. The notebook downloads the official code, the official checkpoint and the test images.
3. Compare the output with results.csv.

## Note on the saved notebook output
The saved output in the notebook is from an earlier run (907 test images, 337 wrong). results.csv is from a later run on 912 images (338 wrong). Both use the same official checkpoint.
