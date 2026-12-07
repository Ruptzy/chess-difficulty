"""Image version of the CNN: every position is drawn as a 128 x 128 colour
picture of a chess board and the network learns from the pixels alone.

Usage: python train_pixels.py [epochs=10] [name=pixels]
       python train_pixels.py samples        (only write example pictures)

The pictures are drawn on the graphics card from the stored positions, from
the side of the player to move (their pieces are the light ones).  Training
pictures get a random board colour scheme, brightness and noise, so the
network cannot rely on exact pixel values.
"""
import json
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import dataset as D
from common import OUT
from model import DEV, Block, metrics, predict, train

SQ = 16                                   # pixels per square -> 128 x 128 picture
GLYPHS = "\u265F\u265E\u265D\u265C\u265B\u265A"      # pawn, knight, bishop, rook, queen, king
THEMES = [((238, 238, 210), (118, 150, 86)),          # green (used for validation and test)
          ((240, 217, 181), (181, 136, 99)),          # brown
          ((222, 227, 230), (140, 162, 173)),         # blue-grey
          ((232, 235, 239), (125, 135, 150))]         # grey


def sprites():
    """[12,4,SQ,SQ] float: colour (already multiplied by coverage) and coverage for each piece."""
    font = ImageFont.truetype(r"C:\Windows\Fonts\seguisym.ttf", 54)
    out = np.zeros((12, 4, SQ, SQ), dtype=np.float32)
    for side, (fill, edge) in enumerate([((248, 248, 244), (25, 25, 25)), ((40, 40, 40), (110, 110, 110))]):
        for i, g in enumerate(GLYPHS):
            mask = Image.new("L", (64, 64), 0)
            ImageDraw.Draw(mask).text((32, 30), g, font=font, fill=255, anchor="mm")
            outline = mask.filter(ImageFilter.MaxFilter(7))
            rgba = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
            rgba.paste(Image.new("RGBA", (64, 64), edge + (255,)), mask=outline)
            rgba.paste(Image.new("RGBA", (64, 64), fill + (255,)), mask=mask)
            a = np.asarray(rgba.resize((SQ, SQ), Image.LANCZOS), dtype=np.float32) / 255.0
            out[side * 6 + i, :3] = (a[..., :3] * a[..., 3:]).transpose(2, 0, 1)
            out[side * 6 + i, 3] = a[..., 3]
    return torch.from_numpy(out)


def backgrounds():
    """[themes,3,128,128] empty boards."""
    r, c = np.indices((8, 8))
    dark = ((r + c) % 2 == 1)
    bgs = []
    for light, dk in THEMES:
        sq = np.where(dark[..., None], np.array(dk), np.array(light)) / 255.0      # [8,8,3]
        bgs.append(np.kron(sq.transpose(2, 0, 1), np.ones((SQ, SQ))))
    return torch.tensor(np.stack(bgs), dtype=torch.float32)


class Renderer(nn.Module):
    """Positions -> pictures, on the graphics card."""

    def __init__(self):
        super().__init__()
        self.register_buffer("sprites", sprites())
        self.register_buffer("bg", backgrounds())

    def forward(self, planes, augment=False):
        pieces = planes[:, :12].float().flip(2)                    # row 0 = far side of the board
        layer = F.conv_transpose2d(pieces, self.sprites.to(pieces.dtype), stride=SQ)   # [B,4,128,128]
        n = len(planes)
        theme = torch.randint(len(THEMES), (n,), device=planes.device) if augment else torch.zeros(n, dtype=torch.long, device=planes.device)
        img = self.bg[theme] * (1 - layer[:, 3:]) + layer[:, :3]
        if augment:
            img = img * (0.9 + 0.2 * torch.rand(n, 1, 1, 1, device=img.device)) + 0.02 * torch.randn_like(img)
        return img.clamp(0, 1)


class PixelNet(nn.Module):
    """Board picture + player information -> mistake risk.
    Three strided convolutions shrink 128 x 128 pixels to an 8 x 8 grid, then the
    same residual tower and head as the CNN that reads the position directly."""

    def __init__(self, filters=128, blocks=8, n_scalars=29, dropout=0.3):
        super().__init__()
        self.render = Renderer()

        def down(i, o, k, st):
            return nn.Sequential(nn.Conv2d(i, o, k, stride=st, padding=(k - st) // 2, bias=False), nn.BatchNorm2d(o), nn.ReLU())
        self.stem = nn.Sequential(down(3, 48, 8, 4), down(48, 96, 4, 2), down(96, filters, 4, 2))
        self.film = nn.Linear(n_scalars, filters)
        self.tower = nn.Sequential(*[Block(filters) for _ in range(blocks)])
        self.reduce = nn.Sequential(nn.Conv2d(filters, 16, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU())
        self.sc = nn.Sequential(nn.Linear(n_scalars, 32), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(16 * 64 + 32, 256), nn.ReLU(), nn.Dropout(dropout), nn.Linear(256, 1))

    def forward(self, x, s):
        img = (self.render(x, augment=self.training) - 0.5) / 0.25
        h = self.stem(img.contiguous(memory_format=torch.channels_last)) + self.film(s)[:, :, None, None]
        h = self.reduce(self.tower(h)).flatten(1)
        return self.head(torch.cat([h, self.sc(s)], dim=1)).squeeze(1)

    def param_groups(self, lr):
        return [{"params": [p for p in self.parameters() if p.requires_grad], "lr": lr}]


def save_samples(P, y, elo, n=1000):
    """Write example pictures and a contact sheet, so the image dataset can be inspected."""
    folder = OUT / "board_images"
    folder.mkdir(exist_ok=True)
    r = Renderer().to(DEV)
    idx = np.random.default_rng(0).choice(len(y), n, replace=False)
    imgs = (r(torch.from_numpy(P[idx]).to(DEV)) * 255).byte().permute(0, 2, 3, 1).cpu().numpy()
    for i, im in zip(idx, imgs):
        Image.fromarray(im).save(folder / f"pos{i:07d}_rating{int(elo[i])}_{'mistake' if y[i] else 'ok'}.png")
    pick = np.concatenate([np.where(y[idx] == 1)[0][:6], np.where(y[idx] == 0)[0][:6]])
    sheet = Image.new("RGB", (6 * 266 + 10, 2 * 266 + 10), (244, 238, 223))
    for k, j in enumerate(pick):
        sheet.paste(Image.fromarray(imgs[j]).resize((256, 256), Image.NEAREST), (10 + (k % 6) * 266, 10 + (k // 6) * 266))
    sheet.save(OUT / "board_images_sheet.png")
    print("wrote", n, "pictures to", folder, flush=True)


if __name__ == "__main__":
    torch.backends.cudnn.benchmark = True
    args = [a for a in sys.argv[1:] if "=" in a]
    opts = dict(a.split("=") for a in args)
    epochs, name = int(opts.get("epochs", 10)), opts.get("name", "pixels")
    d = D.load("lichess_all")
    part = D.split_by_game(d)
    P, y = D.planes(d), d["y"]
    F_raw, _ = D.features(d)
    S, _, _ = D.standardize(F_raw, fit_mask=(part == 0))
    te = part == 2
    save_samples(P[te], y[te], d["elo_self"][te])
    if "samples" in sys.argv:
        sys.exit()

    def gpu(mask):
        return torch.from_numpy(P[mask]).to(DEV), torch.from_numpy(S[mask]).to(DEV), torch.from_numpy(y[mask]).to(DEV)

    Xva, Sva, yva = gpu(part == 1)
    Xtr, Str, ytr = gpu(part == 0)
    t0 = time.time()
    model, hist = train(Xtr, Str, ytr, Xva, Sva, yva, lr=float(opts.get("lr", 3e-3)), epochs=epochs, patience=3,
                        tag=name, model_fn=lambda: PixelNet(n_scalars=S.shape[1]).to(memory_format=torch.channels_last))
    del Xtr, Str, ytr
    Xte, Ste, yte = gpu(te)
    p = predict(model, Xte, Ste)
    m = metrics(yte.cpu().numpy(), p)
    print("TEST", m, flush=True)
    torch.save({"state": model.state_dict()}, OUT / f"{name}.pt")
    np.savez(OUT / f"{name}_preds.npz", p=p, y=yte.cpu().numpy())
    json.dump({"picture": "128x128 RGB, 16 px per square", "n_train": int((part == 0).sum()), "history": hist, "test": m,
               "minutes": (time.time() - t0) / 60,
               "params_m": sum(q.numel() for q in model.parameters()) / 1e6}, open(OUT / f"{name}.json", "w"), indent=1)
