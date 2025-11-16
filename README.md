📝 Handwritten Page Reconstruction Using Pix2Pix GAN
Final Year Major Project — 2026

Student: Ashutosh Pradhan
Mentor: Dr. Prabhat Dansena

🚀 Abstract

Handwritten documents collected from students often contain noise, shadows, border artifacts, and inconsistent writing quality. This project presents a deep learning–based solution to reconstruct clean, high-quality handwritten pages directly from their binarized (black–white) forms.

We implement a Pix2Pix Conditional GAN (cGAN) model that learns a mapping:

Binarized Image  →  Clean Colored Reconstructed Page


The model effectively preserves handwriting strokes, equations, and structure while removing background noise and improving readability.

🎯 Problem Statement

Traditional document scanning introduces:

Shadows & dark borders

Uneven brightness

Paper folds & wrinkles

Loss of fine writing details

Manual cleaning is slow and inaccurate.

Goal:

Build an automated system that reconstructs a clean handwritten page from its noisy/binarized version using supervised deep learning.

💡 Motivation

This project is useful for:

✔ Automated answer-sheet processing
✔ Digitizing handwritten notes
✔ Cleaning old scanned documents
✔ College evaluation systems
✔ Handwriting preservation

Supports OCR, which enables:

Marks extraction

Keyword detection

Searchable handwritten documents

🏗️ System Architecture
Raw Scanned Page
      │
      ▼
Margin Removal + Cropping
      │
      ▼
Binarization (Thresholding)
      │
      ▼
Patch Extraction (256×256)
      │
      ▼
Training Pix2Pix cGAN
      │
      ▼
Generator → Reconstructs Clean Page

🧠 Model Used — Pix2Pix GAN

Pix2Pix is a conditional GAN architecture with:

✔ UNet Generator

Inputs a 256×256 binarized patch

Outputs a reconstructed colored patch

✔ PatchGAN Discriminator

Evaluates if generated patch is real/fake

✔ Loss Functions

GAN Loss

L1 Reconstruction Loss

Final Loss = L_GAN + λ * L1

📁 Project Structure
handwritten_page_reconstruction/
│
├── data_sample/
│   └── person_1/1.3.png
│
├── scripts/
│   ├── remove_margins.py
│   ├── binarize_pages.py
│   ├── extract_patches.py
│   ├── models.py
│   ├── train_pix2pix.py
│   └── reconstruct_page.py
│
├── notebooks/
│   └── major_project_colab.ipynb
│
├── outputs/
│   ├── epoch_200_grid.png
│   └── comparison_best_worst.png
│
├── models/     # Empty here (weights stored on Drive)
│
├── README.md
├── requirements.txt
├── .gitignore
└── LICENSE

📥 Download Trained Models (Final – Epoch 200)
🟣 Generator (G):

🔗 https://drive.google.com/file/d/1PU6wfZBfH4srRgUeKGZpQ2kvLiI62OVt/view?usp=sharing

🔵 Discriminator (D):

🔗 https://drive.google.com/file/d/1lkHyzKu03oWIsW0KeB0XOnYYSeipz8CP/view?usp=sharing

Place these files into:

models/

⚙️ Installation
git clone https://github.com/Ashutosh-pradhan007/Handwritten-page-reconstruction
cd Handwritten-page-reconstruction
pip install -r requirements.txt

▶️ How to Train (Colab Recommended)

Open:

notebooks/major_project_colab.ipynb


Run steps:

Mount Google Drive

Load dataset

Run preprocessing

Train:

python scripts/train_pix2pix.py --epochs 200 --batch 4

🔍 Inference — Reconstruct a Full Page
python scripts/reconstruct_page.py \
  --input path/to/bin_full/person_1/1.3.png \
  --output outputs/person1_page3_recon.png \
  --generator models/G_epoch_200.pth

🧪 Evaluation Metrics
Metric	Score
PSNR	~8.74
SSIM	~0.82
CER	~0.09

Low CER shows high handwriting preservation.

📸 Sample Results

Input (Binary) → Reconstructed → Ground Truth

![alt text](image.png)

📄 License

This project is licensed under the MIT License (see LICENSE).

📞 Contact

Ashutosh Pradhan
📧 Email: ashutoshsunil65@gmail.com
🔗 GitHub: https://github.com/Ashutosh-pradhan007
