"""M4 | Küçük U-Net: sentetik şekiller, ayrı eğitim/doğrulama, gerçek eğitim."""
from pathlib import Path
import math
import numpy as np
import cv2
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader

ROOT = Path(__file__).resolve().parent
DEFAULT = ROOT / 'weights' / 'unet_demo.pt'
LOCAL = ROOT / 'weights' / 'unet_local.pt'


def conv_block(cin, cout):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU())


class UNet(nn.Module):
    """Modern same-padding örneği; özgün 2015 mimarisinin birebir kopyası değil."""
    def __init__(self, base=8):
        super().__init__()
        self.enc1 = conv_block(3, base)
        self.enc2 = conv_block(base, base * 2)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = conv_block(base * 2, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = conv_block(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = conv_block(base * 2, base)
        self.head = nn.Conv2d(base, 1, 1)

    def forward(self, x, trace=False):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        b = self.bottleneck(self.pool(e2))
        c2 = torch.cat([self.up2(b), e2], dim=1)
        d2 = self.dec2(c2)
        c1 = torch.cat([self.up1(d2), e1], dim=1)
        d1 = self.dec1(c1)
        logits = self.head(d1)
        if trace:
            shapes = {name: tuple(t.shape) for name, t in [
                ('Girdi', x), ('Encoder 1', e1), ('Encoder 2', e2),
                ('Bottleneck', b), ('Concat 2', c2), ('Decoder 2', d2),
                ('Concat 1', c1), ('Decoder 1', d1), ('Logit', logits)]}
            return logits, shapes
        return logits


def make_shapes(n, seed, size=64):
    """Gerçek dünya verisi değil: hedef şekiller kodla oluşturulur."""
    rng = np.random.default_rng(seed)
    images, masks = [], []
    for _ in range(n):
        y = np.zeros((size, size), np.uint8)
        for _ in range(int(rng.integers(1, 3))):
            x0, y0 = map(int, rng.integers(13, size - 12, size=2))
            radius = int(rng.integers(6, 13))
            if rng.random() < .5:
                cv2.circle(y, (x0, y0), radius, 1, -1)
            else:
                cv2.rectangle(y, (x0-radius, y0-radius), (x0+radius, y0+radius), 1, -1)
        bg = rng.uniform(.08, .32, (1, 1, 3)).astype(np.float32)
        fg = rng.uniform(.55, .92, (1, 1, 3)).astype(np.float32)
        texture = rng.normal(0, .09, (size, size, 3)).astype(np.float32)
        img = np.where(y[..., None] > 0, fg, bg) + texture
        distractor = np.zeros((size, size), np.uint8)
        cv2.circle(distractor, tuple(map(int, rng.integers(5, size-5, 2))), 4, 1, -1)
        img += ((distractor > 0) & (y == 0))[..., None] * .12
        images.append(np.clip(img, 0, 1).transpose(2, 0, 1).astype(np.float32))
        masks.append(y[None].astype(np.float32))
    return torch.from_numpy(np.stack(images)), torch.from_numpy(np.stack(masks))


def soft_dice_loss(logits, target, eps=1e-6):
    p = logits.sigmoid().flatten(1)
    g = target.flatten(1)
    return 1 - ((2 * (p*g).sum(1) + eps) / (p.sum(1) + g.sum(1) + eps)).mean()


def training_loss(logits, target, choice):
    bce = nn.functional.binary_cross_entropy_with_logits(logits, target)
    dice = soft_dice_loss(logits, target)
    if choice == 'BCE':
        return bce
    if choice == 'Dice':
        return dice
    if choice == 'BCE + Dice':
        return bce + dice
    raise ValueError('Bilinmeyen kayıp')


def train_unet(epochs=12, lr=.003, choice='BCE + Dice', device='cpu',
               save_path=DEFAULT, progress=None, train_n=192, val_n=48, batch=16):
    if not (1 <= epochs <= 30 and math.isfinite(lr) and lr > 0):
        raise ValueError('Eğitim parametreleri geçersiz.')
    torch.manual_seed(521)
    train_x, train_y = make_shapes(train_n, 521)
    val_x, val_y = make_shapes(val_n, 522)
    loader = DataLoader(TensorDataset(train_x, train_y), batch_size=batch,
                        shuffle=True, generator=torch.Generator().manual_seed(521))
    val_loader = DataLoader(TensorDataset(val_x, val_y), batch_size=batch, shuffle=False)
    model = UNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        train_total = 0.
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = training_loss(model(x), y, choice)
            loss.backward()
            optimizer.step()
            train_total += loss.item() * len(x)
        model.eval()
        val_total = dice_total = 0.
        with torch.inference_mode():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                val_total += training_loss(logits, y, choice).item() * len(x)
                p = (logits.sigmoid() >= .5).flatten(1)
                g = y.bool().flatten(1)
                dice = (2*(p & g).sum(1) + 1e-6) / (p.sum(1) + g.sum(1) + 1e-6)
                dice_total += dice.sum().item()
        row = {'epoch': epoch, 'train_loss': train_total/train_n,
               'val_loss': val_total/val_n, 'val_dice': dice_total/val_n}
        history.append(row)
        if progress:
            progress(row, epochs)
    checkpoint = {'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
                  'history': history, 'base': 8, 'train_n': train_n, 'val_n': val_n,
                  'train_seed': 521, 'val_seed': 522, 'model_seed': 521,
                  'size': 64, 'loss': choice, 'lr': lr, 'batch': batch,
                  'device': str(device), 'torch_version': str(torch.__version__)}
    path = Path(save_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    torch.save(checkpoint, temp)
    temp.replace(path)
    return checkpoint


def load_demo(path=DEFAULT, device='cpu'):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model = UNet(base=checkpoint['base'])
    model.load_state_dict(checkpoint['state_dict'])
    return model.to(device).eval(), checkpoint


if __name__ == '__main__':
    torch.set_num_threads(min(4, torch.get_num_threads()))
    train_unet(progress=lambda row, n: print(f"{row['epoch']:2}/{n} train={row['train_loss']:.4f} val={row['val_loss']:.4f} Dice={row['val_dice']:.4f}", flush=True))
