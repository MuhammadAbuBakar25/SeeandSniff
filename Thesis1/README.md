# Thesis-I: See & Sniff failure analysis

Muhammad Abu Bakar (MSDS25052), supervisor Dr. Mohsen Ali.

The base code is the authors' (this repository is a fork of their code). I ran the authors' code for training and evaluation. The analysis notebooks and scripts in this folder are mine.

## Where things are
- Checkpoint, zips and large files: https://huggingface.co/ABUBAKAR26/seeandsniff-ckpt
- Results file: results.csv (912 test images)

## Setup used
- Hardware: 1x Tesla T4 (Kaggle)
- Training: 500 epochs, batch 64, AdamW (weight decay 0.05), learning rate 5e-5 with cosine schedule, temperature 0.07, seed 30 (about 5 h 20 min)
- Test images: 912 of the 1,000 test images were available (the rest are dead links)

## Results (official checkpoint, 912 images)
- Top-1: 62.94% (574 correct, 338 wrong)
- True smell in the top 5: 92.65%
- Most frequent confusions: tomato -> mandarin orange (12), kiwi -> mustard (10), brussels sprouts -> asparagus (10)

## How to reproduce
1. Clone this repository and install the requirements of the authors' code.
2. Download the checkpoint from the Hugging Face link above.
3. Run the failure-analysis notebook on the test images.
4. Compare the output with results.csv.
