# train_pix2pix.py
"""
Train Pix2Pix (U-Net generator + PatchGAN discriminator) on your dataset.
Dataset folder layout expected:
 processed/dataset/
    train/input/*.png   <-- binary (3-channel)
    train/target/*.png  <-- color (3-channel)
    test/input/*.png
    test/target/*.png
"""

import os, argparse, time
from glob import glob
import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
import torchvision.utils as vutils

from models import UNetGenerator, PatchDiscriminator

# ---------------- Dataset ----------------
class PatchDataset(Dataset):
    def __init__(self, root, split='train', size=256):
        self.in_dir = os.path.join(root, split, "input")
        self.tgt_dir = os.path.join(root, split, "target")
        self.files = sorted([os.path.basename(p) for p in glob(os.path.join(self.in_dir, "*.png"))])
        self.size = size
        self.transform_in = T.Compose([
            T.Resize((size, size)),
            T.ToTensor(),
        ])
        self.transform_tgt = T.Compose([
            T.Resize((size, size)),
            T.ToTensor(),
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        name = self.files[idx]
        inp = Image.open(os.path.join(self.in_dir, name)).convert("RGB")
        tgt = Image.open(os.path.join(self.tgt_dir, name)).convert("RGB")
        inp = self.transform_in(inp)   # [0,1]
        tgt = self.transform_tgt(tgt)
        # Normalize to [-1,1] for tanh output
        inp = inp * 2.0 - 1.0
        tgt = tgt * 2.0 - 1.0
        return inp, tgt, name

# ---------------- utils ----------------
def weights_init(m):
    if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
        nn.init.normal_(m.weight.data, 0.0, 0.02)

def save_sample_grid(save_dir, epoch, inp, pred, tgt, nrow=4):
    # inp,pred,tgt are tensors in [-1,1]
    os.makedirs(save_dir, exist_ok=True)
    # convert to [0,1]
    inp_v = (inp + 1.0) / 2.0
    pred_v = (pred + 1.0) / 2.0
    tgt_v = (tgt + 1.0) / 2.0
    # stack in rows: for each sample: inp | pred | tgt (so columns=3)
    # build grid by concatenating along batch dimension
    concat = torch.cat([inp_v, pred_v, tgt_v], dim=0)  # 3*B x C x H x W
    vutils.save_image(concat, os.path.join(save_dir, f"epoch_{epoch:03d}_grid.png"), nrow=nrow, normalize=False)

# ---------------- training ----------------
def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.force_cpu else "cpu")
    print("Device:", device)

    # dataset
    train_ds = PatchDataset(args.root, "train", size=args.size)
    test_ds  = PatchDataset(args.root, "test", size=args.size)
    print("Train patches:", len(train_ds), "Test patches:", len(test_ds))

    loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=0, pin_memory=(device.type=='cuda'))
    val_loader = DataLoader(test_ds, batch_size=args.batch, shuffle=False, num_workers=0, pin_memory=(device.type=='cuda'))

    # models
    G = UNetGenerator().to(device)
    D = PatchDiscriminator().to(device)
    G.apply(weights_init)
    D.apply(weights_init)

    # losses & optim
    criterion_GAN = nn.BCEWithLogitsLoss()
    criterion_L1 = nn.L1Loss()
    optG = optim.Adam(G.parameters(), lr=args.lr, betas=(0.5, 0.999))
    optD = optim.Adam(D.parameters(), lr=args.lr, betas=(0.5, 0.999))

    real_label = 1.0
    fake_label = 0.0

    start_epoch = 0

    # optionally pretrain generator with L1 only
    if args.pretrain_epochs > 0:
        print("Pretraining generator for", args.pretrain_epochs, "epochs (L1 loss only)...")
        for epoch in range(args.pretrain_epochs):
            G.train()
            running = 0.0
            for inp, tgt, _ in loader:
                inp = inp.to(device); tgt = tgt.to(device)
                optG.zero_grad()
                pred = G(inp)
                loss_l1 = criterion_L1(pred, tgt) * args.lambda_l1
                loss_l1.backward()
                optG.step()
                running += loss_l1.item()
            print(f"Pretrain Epoch {epoch+1}/{args.pretrain_epochs} L1 loss: {running/len(loader):.4f}")
            # save sample
            G.eval()
            with torch.no_grad():
                s_inp, s_tgt, _ = next(iter(val_loader))
                s_inp = s_inp.to(device); s_tgt = s_tgt.to(device)
                s_pred = G(s_inp)
                save_sample_grid(args.save_dir, epoch+1, s_inp.cpu(), s_pred.cpu(), s_tgt.cpu(), nrow=min(4, s_inp.size(0)))
            torch.save(G.state_dict(), os.path.join(args.save_dir, f"G_pretrain_epoch{epoch+1}.pth"))

    # training GAN
    print("Starting adversarial training for", args.epochs, "epochs")
    for epoch in range(start_epoch, args.epochs):
        G.train(); D.train()
        epoch_g_loss = 0.0; epoch_d_loss = 0.0
        pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{args.epochs}", unit="batch")
        for inp, tgt, _ in pbar:
            inp = inp.to(device); tgt = tgt.to(device)
            batch_size = inp.size(0)
            # Train D: real
            D.zero_grad()
            real_pair = torch.cat([inp, tgt], dim=1)  # B x 6 x H x W
            out_real = D(real_pair)
            label_real = torch.full_like(out_real, real_label, device=device)
            loss_D_real = criterion_GAN(out_real, label_real)
            # Train D: fake
            fake = G(inp)
            fake_pair = torch.cat([inp, fake.detach()], dim=1)
            out_fake = D(fake_pair)
            label_fake = torch.full_like(out_fake, fake_label, device=device)
            loss_D_fake = criterion_GAN(out_fake, label_fake)
            loss_D = (loss_D_real + loss_D_fake) * 0.5
            loss_D.backward(); optD.step()

            # Train G
            G.zero_grad()
            fake_for_G = torch.cat([inp, fake], dim=1)
            out_for_G = D(fake_for_G)
            label_real_for_G = torch.full_like(out_for_G, real_label, device=device)
            loss_G_GAN = criterion_GAN(out_for_G, label_real_for_G)
            loss_G_L1 = criterion_L1(fake, tgt) * args.lambda_l1
            loss_G = loss_G_GAN + loss_G_L1
            loss_G.backward(); optG.step()

            epoch_g_loss += loss_G.item()
            epoch_d_loss += loss_D.item()
            pbar.set_postfix(G=f"{epoch_g_loss/((pbar.n+1) if pbar.n else 1):.4f}", D=f"{epoch_d_loss/((pbar.n+1) if pbar.n else 1):.4f}")

        # end epoch: save checkpoints and sample
        G.eval()
        with torch.no_grad():
            batch = next(iter(val_loader))
            s_inp, s_tgt, _ = batch
            s_inp = s_inp.to(device); s_tgt = s_tgt.to(device)
            s_pred = G(s_inp)
            save_sample_grid(args.save_dir, epoch+1, s_inp.cpu(), s_pred.cpu(), s_tgt.cpu(), nrow=min(4, s_inp.size(0)))
        torch.save(G.state_dict(), os.path.join(args.save_dir, f"G_epoch_{epoch+1}.pth"))
        torch.save(D.state_dict(), os.path.join(args.save_dir, f"D_epoch_{epoch+1}.pth"))
        print(f"Epoch {epoch+1} done. G_loss: {epoch_g_loss/len(loader):.4f} D_loss: {epoch_d_loss/len(loader):.4f}")

    print("Training finished. Models saved in:", args.save_dir)


# ---------------- CLI ----------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default=r"C:\Users\ashut\major_project1\processed\dataset", help="dataset root")
    parser.add_argument("--save_dir", type=str, default=r"C:\Users\ashut\major_project1\models", help="where to save models & samples")
    parser.add_argument("--epochs", type=int, default=100, help="adversarial epochs")
    parser.add_argument("--pretrain_epochs", type=int, default=0, help="pretrain generator with L1")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lambda_l1", type=float, default=100.0)
    parser.add_argument("--force_cpu", action="store_true", help="force CPU even if CUDA available")
    args = parser.parse_args()
    os.makedirs(args.save_dir, exist_ok=True)
    train(args)
