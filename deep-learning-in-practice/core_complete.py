"""Book 6, Chapter 19 helpers: Chapters 0-18, plus the capstone."""

import urllib.request
from pathlib import Path

import re
import numpy as np
import torch
from torch import nn

SEED = 6
torch.set_num_threads(1)   # one thread: the same numbers on every machine
DATA = Path("data")
URL = ("https://raw.githubusercontent.com/Muhammads786/"
       "practical-math-ml-books/main/deep-learning-in-practice/data/")
DATA5 = Path("data5")      # Book 5's customer table, for Chapter 2
URL5 = URL.replace("deep-learning-in-practice", "applied-machine-learning")

# What a digit costs (Chapter 0, Question 2)
KEY_COST = 0.04      # a person keys one digit
ERROR_COST = 3.00    # a wrong quantity reaches the stock system
HUMAN_ERROR = 0.005  # people mis-key 1 digit in 200


def fetch(name):
    """The path to a data file, downloaded from the book's repo once."""
    f = DATA / name
    if not f.exists():
        DATA.mkdir(exist_ok=True)
        urllib.request.urlretrieve(URL + name, f)
    return f


def seed_all(seed=SEED):
    """Seed NumPy and PyTorch, so that a run repeats exactly."""
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_dockets():
    """Images (n, 28, 28) as uint8, labels 0-9, and each digit's writer."""
    d = np.load(fetch("dockets.npz"))
    return d["images"], d["labels"], d["writer"]


def writer_split(writer, seed=SEED):
    """'train', 'valid' or 'test' for each digit, by writer: 280 writers
    train, 60 validate and 60 are kept back; no writer is in two parts."""
    order = np.random.default_rng(seed).permutation(400)
    part = np.empty(400, dtype=object)
    part[order[:280]] = "train"
    part[order[280:340]] = "valid"
    part[order[340:]] = "test"
    return part[writer]


def as_tensors(images, labels):
    """Flatten each image to 784 numbers in [0, 1], as tensors."""
    X = torch.tensor(images, dtype=torch.float32)
    X = X.reshape(len(images), -1) / 255
    return X, torch.tensor(labels, dtype=torch.int64)


def digit_net(hidden=128):
    """784 pixels -> hidden ReLU units -> 10 scores."""
    return nn.Sequential(nn.Linear(784, hidden), nn.ReLU(),
                         nn.Linear(hidden, 10))


def n_correct(logits, y):
    """How many predictions (the largest score) equal the label."""
    return int((logits.argmax(1) == y).sum())


def fit(model, X, y, epochs=5, lr=0.1, batch=128, seed=SEED):
    """Mini-batch training with plain SGD; returns each epoch's
    mean training loss."""
    torch.manual_seed(seed)
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    losses = []
    for _ in range(epochs):
        order = torch.randperm(len(X))
        total = 0.0
        for i in range(0, len(X), batch):
            idx = order[i:i + batch]
            loss = nn.functional.cross_entropy(model(X[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(idx)
        losses.append(total / len(X))
    return losses


def policy_cost(conf, pred, y, threshold, error_cost=ERROR_COST):
    """Cost per 1,000 digits when the model reads digits it is at least
    `threshold` sure of and people key the rest; also the counts."""
    ok = conf >= threshold
    wrong = int(((pred != y) & ok).sum())
    keyed = int((~ok).sum())
    per_key = KEY_COST + HUMAN_ERROR * error_cost
    cost = (wrong * error_cost + keyed * per_key) / len(y) * 1000
    return cost, int(ok.sum()), wrong


def money(x):
    """$1,234.56 style, with two decimals."""
    return f"-${-x:,.2f}" if x < 0 else f"${x:,.2f}"


# ---- Chapter 1: tensors and autograd

def nbytes(t):
    """Memory held by a tensor's elements, in bytes."""
    return t.element_size() * t.nelement()


def numeric_grad(f, x, eps=1e-6):
    """Central-difference gradient of a scalar function f at x (float64):
    (f(x + eps) - f(x - eps)) / (2 eps), one element at a time."""
    g = torch.zeros_like(x)
    flat, gflat = x.view(-1), g.view(-1)
    for i in range(flat.numel()):
        old = flat[i].item()
        flat[i] = old + eps
        up = f(x).item()
        flat[i] = old - eps
        down = f(x).item()
        flat[i] = old
        gflat[i] = (up - down) / (2 * eps)
    return g


# ---- Chapter 2: the training loop done right

class Dockets(torch.utils.data.Dataset):
    """Docket digits as a Dataset: item i is (image (1, 28, 28) in [0, 1],
    label). `flat=True` gives 784 numbers instead, for Linear layers."""

    def __init__(self, images, labels, flat=True):
        self.x = torch.tensor(images, dtype=torch.float32) / 255
        self.y = torch.tensor(labels, dtype=torch.int64)
        self.flat = flat

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = self.x[i].reshape(-1) if self.flat else self.x[i][None]
        return x, self.y[i]


def loader(dataset, batch=128, shuffle=False, seed=SEED):
    """A DataLoader whose shuffling is seeded, so every run repeats."""
    g = torch.Generator().manual_seed(seed)
    return torch.utils.data.DataLoader(dataset, batch_size=batch,
                                       shuffle=shuffle, generator=g)


def train_epoch(model, batches, opt, loss_fn=nn.functional.cross_entropy,
                sched=None, clip=None, augment=None):
    """One pass over the training batches; returns the mean loss.
    sched: a scheduler stepped after every batch; clip: the largest
    gradient norm allowed (Chapter 3); augment: a function applied to
    each training batch of inputs (Chapter 4)."""
    model.train()
    total, n = 0.0, 0
    for x, y in batches:
        if augment is not None:
            x = augment(x)
        loss = loss_fn(model(x), y)
        opt.zero_grad()
        loss.backward()
        if clip is not None:
            nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        if sched is not None:
            sched.step()
        total += loss.item() * len(y)
        n += len(y)
    return total / n


@torch.no_grad()
def evaluate(model, batches, loss_fn=nn.functional.cross_entropy):
    """Mean loss and number correct over the batches, in eval mode."""
    model.eval()
    total, right, n = 0.0, 0, 0
    for x, y in batches:
        out = model(x)
        total += loss_fn(out, y).item() * len(y)
        right += n_correct(out, y)
        n += len(y)
    return total / n, right


def save_checkpoint(path, model, opt, epoch, sched=None, batches=None):
    """Everything needed to resume training exactly: weights, optimiser,
    epoch, the schedule if any, PyTorch's random state (dropout) and the
    shuffling state of the training batches if given."""
    ck = {"model": model.state_dict(), "opt": opt.state_dict(),
          "epoch": epoch, "rng": torch.get_rng_state()}
    if sched is not None:
        ck["sched"] = sched.state_dict()
    if batches is not None:
        ck["shuffle"] = batches.generator.get_state()
    torch.save(ck, path)


def load_checkpoint(path, model, opt=None, sched=None, batches=None):
    """Restore a checkpoint; returns the epoch it was saved at. Loads only
    tensors and plain values (weights_only=True), never arbitrary code."""
    ck = torch.load(path, weights_only=True)
    model.load_state_dict(ck["model"])
    if opt is not None:
        opt.load_state_dict(ck["opt"])
        torch.set_rng_state(ck["rng"])
    if sched is not None:
        sched.load_state_dict(ck["sched"])
    if batches is not None:
        batches.generator.set_state(ck["shuffle"])
    return ck["epoch"]


# Book 5's churn table and its offer (Book 5, Chapter 0)
NUMBERS = ["age", "app_user", "email_opt_in", "tenure_months",
           "orders_12m", "spend_12m", "days_since_last_order",
           "returns_12m", "discount_share", "late_delivery_share",
           "support_tickets_90d", "site_visits_30d", "survey_score"]
CATEGORIES = ["region", "channel", "plan", "payment_method"]
SAVE_VALUE, OFFER_COST = 0.35 * 150, 15.0


def load_churn():
    """Book 5's customers with Book 5's own split (its Chapter 1):
    2,400 kept in Book 5's vault, then 7,200 train and 2,400 valid."""
    import pandas as pd
    from sklearn.model_selection import train_test_split
    f = DATA5 / "customers.csv"
    if not f.exists():
        DATA5.mkdir(exist_ok=True)
        urllib.request.urlretrieve(URL5 + "customers.csv", f)
    c = pd.read_csv(f)
    dev, vault = train_test_split(c, test_size=0.2, random_state=2026,
                                  stratify=c["churned"])
    train, valid = train_test_split(dev, test_size=0.25,
                                    random_state=2026,
                                    stratify=dev["churned"])
    part = np.full(len(c), "vault", dtype=object)
    part[c.index.isin(train.index)] = "train"
    part[c.index.isin(valid.index)] = "valid"
    return c, part


def churn_prep():
    """Fill gaps (with a flag), scale numbers, one-hot categories."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    num = make_pipeline(SimpleImputer(strategy="median",
                                      add_indicator=True),
                        StandardScaler())
    return ColumnTransformer([("num", num, NUMBERS),
                              ("cat", OneHotEncoder(), CATEGORIES)],
                             sparse_threshold=0)


def offer_profit(y, p):
    """Profit of offering to everyone whose churn chance p beats the
    break-even OFFER_COST / SAVE_VALUE = 0.286."""
    send = np.asarray(p) > OFFER_COST / SAVE_VALUE
    return float(np.sum(send * (SAVE_VALUE * np.asarray(y) - OFFER_COST)))


# ---- Chapter 3: optimisers and learning rates

def docket_loaders(batch=128, flat=True):
    """Seeded training and validation loaders for the docket digits."""
    images, labels, writer = load_dockets()
    part = writer_split(writer)
    tr, va = part == "train", part == "valid"
    train = loader(Dockets(images[tr], labels[tr], flat), batch,
                   shuffle=True)
    valid = loader(Dockets(images[va], labels[va], flat), batch=1000)
    return train, valid


def run(model, opt, train, valid, epochs, sched=None, clip=None,
        augment=None, loss_fn=nn.functional.cross_entropy):
    """Train for some epochs; returns (train loss, valid loss, correct)
    after each epoch."""
    hist = []
    for _ in range(epochs):
        t = train_epoch(model, train, opt, loss_fn, sched, clip, augment)
        hist.append((t, *evaluate(model, valid)))
    return hist


def lr_range_test(model, opt, batches, lo=1e-4, hi=10.0, steps=150):
    """Raise the learning rate from lo to hi geometrically over `steps`
    batches, recording the loss at each: the learning-rate range test."""
    model.train()
    lrs = np.geomspace(lo, hi, steps)
    losses = []
    it = iter(batches)
    for lr in lrs:
        try:
            x, y = next(it)
        except StopIteration:
            it = iter(batches)
            x, y = next(it)
        for g in opt.param_groups:
            g["lr"] = float(lr)
        loss = nn.functional.cross_entropy(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if not np.isfinite(losses[-1]) or losses[-1] > 4 * losses[0]:
            break
    return lrs[:len(losses)], np.array(losses)


def deep_net(layers=8, width=128):
    """A plain deep network: `layers` hidden ReLU layers of `width`."""
    mods = [nn.Linear(784, width), nn.ReLU()]
    for _ in range(layers - 1):
        mods += [nn.Linear(width, width), nn.ReLU()]
    return nn.Sequential(*mods, nn.Linear(width, 10))


def warmup_cosine(opt, total_steps, warm_steps):
    """Learning rate: a linear warm-up from 1% of the rate over
    warm_steps, then a cosine decay to zero by total_steps."""
    S = torch.optim.lr_scheduler
    warm = S.LinearLR(opt, start_factor=0.01, total_iters=warm_steps)
    cos = S.CosineAnnealingLR(opt, total_steps - warm_steps)
    return S.SequentialLR(opt, [warm, cos], milestones=[warm_steps])


# ---- Chapter 4: generalisation and regularisation

def docket_subset(n, seed=SEED, batch=128):
    """A seeded training loader of n digits from the training writers."""
    images, labels, writer = load_dockets()
    tr = np.flatnonzero(writer_split(writer) == "train")
    pick = np.random.default_rng(seed).permutation(tr)[:n]
    return loader(Dockets(images[pick], labels[pick]), batch, shuffle=True)


class Jitter:
    """Random small shifts and rotations of flattened 28 x 28 digits,
    drawn from a seeded generator: data augmentation."""

    def __init__(self, shift=2, degrees=10, seed=SEED):
        self.shift, self.degrees = shift / 14, np.deg2rad(degrees)
        self.g = torch.Generator().manual_seed(seed)

    def __call__(self, x):
        n = len(x)
        a = (torch.rand(n, generator=self.g) * 2 - 1) * self.degrees
        t = (torch.rand(n, 2, generator=self.g) * 2 - 1) * self.shift
        theta = torch.zeros(n, 2, 3)
        theta[:, 0, 0], theta[:, 0, 1] = torch.cos(a), -torch.sin(a)
        theta[:, 1, 0], theta[:, 1, 1] = torch.sin(a), torch.cos(a)
        theta[:, :, 2] = t
        img = x.reshape(n, 1, 28, 28)
        grid = nn.functional.affine_grid(theta, img.shape,
                                         align_corners=False)
        out = nn.functional.grid_sample(img, grid, align_corners=False)
        return out.reshape(n, -1)


def correct_on(model, batches):
    """Digits correct on a loader, in evaluation mode."""
    return evaluate(model, batches)[1]


def fit_early(model, opt, train, valid, max_epochs=50, patience=3,
              path="best.pt", **kw):
    """Train until the validation loss hasn't improved for `patience`
    epochs; restore the best model. Returns (best epoch, epochs run)."""
    best, best_epoch = float("inf"), 0
    for epoch in range(1, max_epochs + 1):
        train_epoch(model, train, opt, **kw)
        loss, _ = evaluate(model, valid)
        if loss < best:
            best, best_epoch = loss, epoch
            torch.save(model.state_dict(), path)
        elif epoch - best_epoch >= patience:
            break
    model.load_state_dict(torch.load(path, weights_only=True))
    return best_epoch, epoch


def wide_net(p_drop=0.0, hidden=512):
    """784 -> hidden ReLU units -> dropout -> 10 scores."""
    return nn.Sequential(nn.Linear(784, hidden), nn.ReLU(),
                         nn.Dropout(p_drop), nn.Linear(hidden, 10))


def best_cost(model, X, y):
    """The lowest cost per 1,000 digits over a grid of thresholds, and
    the threshold, for Chapter 0's accept-or-refer policy."""
    model.eval()
    with torch.no_grad():
        conf, pred = torch.softmax(model(X), dim=1).max(dim=1)
    grid = (0.9, 0.95, 0.98, 0.99, 0.995, 0.998, 0.999)
    return min((policy_cost(conf, pred, y, t)[0], t) for t in grid)


# ---- Chapter 5: initialisation, normalisation and depth

def he_init(model):
    """He (Kaiming) initialisation for every Linear and Conv2d layer:
    weights with variance 2 / fan_in, biases zero. Returns the model."""
    for m in model.modules():
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
            if m.bias is not None:
                nn.init.zeros_(m.bias)
    return model


def plain_net(layers=8, width=128, norm=None):
    """`layers` hidden ReLU layers; norm 'batch' or 'layer' adds a
    normalisation before each ReLU."""
    mods, d = [], 784
    for _ in range(layers):
        mods.append(nn.Linear(d, width))
        if norm == "batch":
            mods.append(nn.BatchNorm1d(width))
        elif norm == "layer":
            mods.append(nn.LayerNorm(width))
        mods.append(nn.ReLU())
        d = width
    return nn.Sequential(*mods, nn.Linear(width, 10))


class Block(nn.Module):
    """A residual block: x + f(x), with f = norm, ReLU, Linear, twice."""

    def __init__(self, width):
        super().__init__()
        self.f = nn.Sequential(nn.LayerNorm(width), nn.ReLU(),
                               nn.Linear(width, width),
                               nn.LayerNorm(width), nn.ReLU(),
                               nn.Linear(width, width))

    def forward(self, x):
        return x + self.f(x)


def res_net(blocks=4, width=128):
    """784 -> width, then `blocks` residual blocks, then 10 scores."""
    return nn.Sequential(nn.Linear(784, width),
                         *[Block(width) for _ in range(blocks)],
                         nn.LayerNorm(width), nn.ReLU(),
                         nn.Linear(width, 10))


def layer_stats(model, x):
    """The standard deviation of the output of every ReLU, in order."""
    out = []
    hooks = [m.register_forward_hook(
        lambda m, i, o: out.append(o.std().item()))
        for m in model.modules() if isinstance(m, nn.ReLU)]
    with torch.no_grad():
        model(x)
    for h in hooks:
        h.remove()
    return out


# ---- Chapter 6: convolutions

def conv_size(n, k, p=0, s=1):
    """Output width of a convolution or pooling: floor((n + 2p - k) / s) + 1
    for input width n, kernel k, padding p and stride s."""
    return (n + 2 * p - k) // s + 1


def image_loaders(batch=128, part_names=("train", "valid")):
    """Seeded loaders of docket images shaped (1, 28, 28), one per part;
    the first is shuffled."""
    images, labels, writer = load_dockets()
    part = writer_split(writer)
    out = []
    for i, name in enumerate(part_names):
        m = part == name
        out.append(loader(Dockets(images[m], labels[m], flat=False),
                          batch if i == 0 else 1000, shuffle=(i == 0)))
    return out


def lenet(c1=16, c2=32, c_in=1, size=28):
    """Two 5 x 5 convolutions with max pooling, then two Linear layers:
    the shape of LeCun's LeNet. c_in=3, size=32 for colour photos."""
    return nn.Sequential(
        nn.Conv2d(c_in, c1, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(c1, c2, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(c2 * (size // 4) ** 2, 128), nn.ReLU(),
        nn.Linear(128, 10))


def conv_bn(c_in, c_out):
    """A 3 x 3 convolution, batch normalisation and a ReLU."""
    return [nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
            nn.BatchNorm2d(c_out), nn.ReLU()]


def docket_cnn(a=16, b=32):
    """Four 3 x 3 convolutions with BatchNorm in two stages, then dropout
    and two Linear layers: the docket reader of Chapter 6, Lab 8."""
    return nn.Sequential(*conv_bn(1, a), *conv_bn(a, a), nn.MaxPool2d(2),
                         *conv_bn(a, b), *conv_bn(b, b), nn.MaxPool2d(2),
                         nn.Flatten(), nn.Dropout(0.3),
                         nn.Linear(b * 7 * 7, 128), nn.ReLU(),
                         nn.Linear(128, 10))


# ---- Chapter 7: convolutional networks for the catalogue

CLASSES = ["mug", "bottle", "lamp", "chair", "shirt", "plant", "book",
           "clock", "bag", "shoe"]
MISFILE_COST = 2.00    # a product shown under the wrong category
SORT_COST = 0.10       # a person checks and files one photo


def load_catalogue(name="catalogue.npz"):
    """Photos (n, 32, 32, 3) as uint8 and labels 0-9."""
    d = np.load(fetch(name))
    return d["images"], d["labels"]


def catalogue_split(n, seed=SEED):
    """'train' (2/3), 'valid' (1/6) or 'test' (1/6), at random."""
    order = np.random.default_rng(seed).permutation(n)
    part = np.empty(n, dtype=object)
    a, b = int(n * 2 / 3), int(n * 5 / 6)
    part[order[:a]], part[order[a:b]], part[order[b:]] = \
        "train", "valid", "test"
    return part


class Photos(torch.utils.data.Dataset):
    """Colour photos as (3, 32, 32) tensors, standardised per channel
    with the given means and standard deviations."""

    def __init__(self, images, labels, mean, std):
        x = torch.tensor(images, dtype=torch.float32).permute(0, 3, 1, 2)
        self.x = (x / 255 - mean[:, None, None]) / std[:, None, None]
        self.y = torch.tensor(labels, dtype=torch.int64)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


def photo_loaders(batch=128, name="catalogue.npz"):
    """Seeded loaders for the train, valid and test photos, standardised
    with the training photos' channel means and deviations."""
    images, labels = load_catalogue(name)
    part = catalogue_split(len(labels))
    tr = torch.tensor(images[part == "train"], dtype=torch.float32) / 255
    mean, std = tr.mean(dim=(0, 1, 2)), tr.std(dim=(0, 1, 2))
    out = []
    for p in ("train", "valid", "test"):
        m = part == p
        out.append(loader(Photos(images[m], labels[m], mean, std),
                          batch if p == "train" else 1000,
                          shuffle=(p == "train")))
    return out


class ResBlock(nn.Module):
    """Two 3 x 3 convolutions with BatchNorm, added to the input; a 1 x 1
    convolution matches the shape when the block halves the size.
    residual=False drops the addition, leaving a plain stack."""

    def __init__(self, c_in, c_out, stride=1, residual=True):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, stride, 1, bias=False),
            nn.BatchNorm2d(c_out), nn.ReLU(),
            nn.Conv2d(c_out, c_out, 3, 1, 1, bias=False),
            nn.BatchNorm2d(c_out))
        self.residual = residual
        self.skip = nn.Identity() if stride == 1 and c_in == c_out else \
            nn.Sequential(nn.Conv2d(c_in, c_out, 1, stride, bias=False),
                          nn.BatchNorm2d(c_out))

    def forward(self, x):
        out = self.f(x)
        return torch.relu(out + self.skip(x) if self.residual else out)


def small_resnet(widths=(16, 32, 64), blocks=1, residual=True):
    """A stem, `blocks` residual blocks per stage (the first block of each
    later stage halves the size), global average pooling and a Linear
    layer."""
    layers, c = [*conv_bn(3, widths[0])], widths[0]
    for i, w in enumerate(widths):
        for j in range(blocks):
            stride = 2 if i > 0 and j == 0 else 1
            layers.append(ResBlock(c, w, stride, residual))
            c = w
    return nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                         nn.Linear(c, 10))


def fit_photos(model, train, epochs=10, lr=0.1):
    """SGD with momentum, a little weight decay and a one-cycle schedule
    peaking at `lr`, as in Chapter 6, Lab 8. Returns the model."""
    opt = torch.optim.SGD(model.parameters(), lr=lr / 2, momentum=0.9,
                          weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=epochs * len(train))
    for _ in range(epochs):
        train_epoch(model, train, opt, sched=sched)
    return model


def vgg_net(a=16, b=32, c=64):
    """Stages of 3 x 3 convolutions with BatchNorm, halved by max pooling,
    then global average pooling and one Linear layer."""
    return nn.Sequential(*conv_bn(3, a), *conv_bn(a, a), nn.MaxPool2d(2),
                         *conv_bn(a, b), *conv_bn(b, b), nn.MaxPool2d(2),
                         *conv_bn(b, c), nn.AdaptiveAvgPool2d(1),
                         nn.Flatten(), nn.Linear(c, 10))


def catalogue_resnet(path="ch07-resnet.pt"):
    """Lab 4's trained ResNet (three blocks per stage): loaded if saved,
    else trained (about four minutes) and saved."""
    seed_all()
    model = he_init(small_resnet(blocks=3))
    if Path(path).exists():
        model.load_state_dict(torch.load(path, weights_only=True))
    else:
        fit_photos(model, photo_loaders()[0])
        torch.save(model.state_dict(), path)
    return model.eval()


@torch.no_grad()
def predict(model, batches):
    """Softmax probabilities and true labels for every example."""
    model.eval()
    probs, ys = [], []
    for x, y in batches:
        probs.append(torch.softmax(model(x), dim=1))
        ys.append(y)
    return torch.cat(probs), torch.cat(ys)


def filing_cost(conf, pred, y, threshold):
    """Cost per 1,000 photos when the model files the photos it is at
    least `threshold` sure of and people sort the rest; also the counts
    filed and misfiled by the model."""
    ok = conf >= threshold
    wrong = int(((pred != y) & ok).sum())
    per_photo = SORT_COST + HUMAN_ERROR * MISFILE_COST
    cost = (wrong * MISFILE_COST + int((~ok).sum()) * per_photo) \
        / len(y) * 1000
    return cost, int(ok.sum()), wrong


# ---- Chapter 8: augmentation and robustness

class Standardise(nn.Module):
    """Scale photos in [0, 1] by fixed channel means and deviations; as
    the first layer, the scaling is saved with the model's weights."""

    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean)[:, None, None])
        self.register_buffer("std", torch.as_tensor(std)[:, None, None])

    def forward(self, x):
        return (x - self.mean) / self.std


def raw_loaders(batch=128, extra="catalogue_newstudio.npz"):
    """Seeded loaders of photos in [0, 1] for train, valid and the new
    studio's photos, plus the training channel means and deviations."""
    images, labels = load_catalogue()
    part = catalogue_split(len(labels))
    none = torch.zeros(3), torch.ones(3)
    tr = Photos(images[part == "train"], labels[part == "train"], *none)
    va = Photos(images[part == "valid"], labels[part == "valid"], *none)
    ns = Photos(*load_catalogue(extra), *none)
    mean, std = tr.x.mean(dim=(0, 2, 3)), tr.x.std(dim=(0, 2, 3))
    return (loader(tr, batch, shuffle=True), loader(va, 1000),
            loader(ns, 1000), mean, std)


def flip_crop(x, pad=4):
    """Mirror half the photos; shift each by up to `pad` pixels, filling
    the border by repeating the edge."""
    flip = torch.rand(len(x)) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    big = nn.functional.pad(x, (pad,) * 4, mode="replicate")
    i, j = torch.randint(0, 2 * pad + 1, (2, len(x)))
    return torch.stack([big[k, :, i[k]:i[k] + 32, j[k]:j[k] + 32]
                        for k in range(len(x))])


def zoom_shift(x, lo=0.75, hi=1.1, shift=0.15):
    """Mirror half the photos, zoom each in or out by a random factor
    (below 1 makes the product smaller) and shift it by up to `shift` of
    the width; the border repeats the edge."""
    n = len(x)
    z = lo + (hi - lo) * torch.rand(n)
    sign = torch.where(torch.rand(n) < 0.5, -1.0, 1.0)
    theta = torch.zeros(n, 2, 3)
    theta[:, 0, 0] = sign / z
    theta[:, 1, 1] = 1 / z
    theta[:, :, 2] = shift * 2 * (2 * torch.rand(n, 2) - 1)
    grid = nn.functional.affine_grid(theta, list(x.shape),
                                     align_corners=False)
    return nn.functional.grid_sample(x, grid, padding_mode="border",
                                     align_corners=False)


def colour_jitter(x, s=0.3):
    """Random brightness, contrast and colour balance for each photo."""
    n = len(x)
    bright = 1 + s * (2 * torch.rand(n, 1, 1, 1) - 1)
    contrast = 1 + s * (2 * torch.rand(n, 1, 1, 1) - 1)
    balance = 1 + s / 2 * (2 * torch.rand(n, 3, 1, 1) - 1)
    m = x.mean(dim=(1, 2, 3), keepdim=True)
    return (((x - m) * contrast + m) * bright * balance).clamp(0, 1)


def cutout(x, size=8):
    """Grey out one random size x size square of each photo."""
    x = x.clone()
    i, j = torch.randint(-size // 2, 32 - size // 2, (2, len(x)))
    for k in range(len(x)):
        a, b = max(int(i[k]), 0), max(int(j[k]), 0)
        x[k, :, a:int(i[k]) + size, b:int(j[k]) + size] = 0.5
    return x


def compose(*fs):
    """Apply several augmentations in turn."""
    def f(x):
        for g in fs:
            x = g(x)
        return x
    return f


def mixup_loss(alpha=0.2):
    """A loss for train_epoch that blends pairs of photos and their labels:
    mixup. It needs the model, so train_epoch_mixup passes it in."""
    beta = torch.distributions.Beta(alpha, alpha)

    def loss(model, x, y):
        lam = beta.sample().item()
        perm = torch.randperm(len(x))
        out = model(lam * x + (1 - lam) * x[perm])
        ce = nn.functional.cross_entropy
        return lam * ce(out, y) + (1 - lam) * ce(out, y[perm])
    return loss


def train_epoch_mixup(model, batches, opt, sched=None, augment=None,
                      alpha=0.2):
    """train_epoch with mixup: each batch is blended with a shuffled copy
    of itself, and so are its labels."""
    model.train()
    loss_of = mixup_loss(alpha)
    for x, y in batches:
        if augment is not None:
            x = augment(x)
        loss = loss_of(model, x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if sched is not None:
            sched.step()


def fit_augmented(model, train, epochs=10, lr=0.1, augment=None,
                  mixup=False):
    """fit_photos with an augmentation, and mixup if asked."""
    opt = torch.optim.SGD(model.parameters(), lr=lr / 2, momentum=0.9,
                          weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=epochs * len(train))
    for _ in range(epochs):
        if mixup:
            train_epoch_mixup(model, train, opt, sched, augment)
        else:
            train_epoch(model, train, opt, sched=sched, augment=augment)
    return model


@torch.no_grad()
def predict_tta(model, batches):
    """Softmax probabilities averaged over each photo and its mirror image
    (test-time augmentation), and the true labels."""
    model.eval()
    probs, ys = [], []
    for x, y in batches:
        p = torch.softmax(model(x), 1) + torch.softmax(model(x.flip(3)), 1)
        probs.append(p / 2)
        ys.append(y)
    return torch.cat(probs), torch.cat(ys)


def augmented_net(augment=None, mixup=False, epochs=10, lr=0.1):
    """Chapter 8's experiment: a fresh small ResNet (one block per stage)
    behind a Standardise layer, trained with an augmentation; returns the
    model and the valid and new-studio loaders."""
    train, valid, new, mean, std = raw_loaders()
    seed_all()
    model = nn.Sequential(Standardise(mean, std),
                          he_init(small_resnet(blocks=1)))
    fit_augmented(model, train, epochs, lr, augment, mixup)
    return model, valid, new


def catalogue_robust(path="ch08-robust.pt"):
    """Lab 6's network: zoom, shift, mirror and colour jitter for 20
    epochs. Loaded if saved, else trained (about four minutes)."""
    if Path(path).exists():
        train, valid, new, mean, std = raw_loaders()
        model = nn.Sequential(Standardise(mean, std),
                              small_resnet(blocks=1))
        model.load_state_dict(torch.load(path, weights_only=True))
    else:
        model, valid, new = augmented_net(
            compose(zoom_shift, colour_jitter), epochs=20)
        torch.save(model.state_dict(), path)
    return model.eval(), valid, new


# ---- Chapter 9: transfer learning and fine-tuning

NEW_RANGE = ["bag", "shoe"]     # products the supplier doesn't sell


def supplier_loaders(batch=128):
    """Seeded loaders of the supplier's drawings in [0, 1], without the
    NEW_RANGE classes (labels renumbered 0-7), for training and for a
    check; also their channel means and deviations."""
    images, labels = load_catalogue("supplier.npz")
    keep = [CLASSES.index(c) for c in CLASSES if c not in NEW_RANGE]
    m = np.isin(labels, keep)
    images, labels = images[m], np.searchsorted(keep, labels[m])
    none = torch.zeros(3), torch.ones(3)
    n = len(labels) * 9 // 10
    tr = Photos(images[:n], labels[:n], *none)
    ch = Photos(images[n:], labels[n:], *none)
    mean, std = tr.x.mean(dim=(0, 2, 3)), tr.x.std(dim=(0, 2, 3))
    return loader(tr, batch, shuffle=True), loader(ch, 1000), mean, std


def studio_look(x):
    """Make clean catalogue drawings look more like studio photos: a
    random muted backdrop behind the white, blur on half of them, and
    noise. (Domain randomisation: vary what the target will vary.)"""
    n = len(x)
    white = (x > 0.9).all(dim=1, keepdim=True)
    top = (0.35 + 0.55 * torch.rand(n, 1, 1, 1)
           + 0.15 * (torch.rand(n, 3, 1, 1) - 0.5))
    bottom = top * (0.6 + 0.4 * torch.rand(n, 1, 1, 1))
    ramp = torch.linspace(0, 1, 32)[None, None, :, None]
    back = top + (bottom - top) * ramp
    back = back + 0.15 * (torch.rand(n, 1, 1, 1) - 0.5)
    x = torch.where(white, back.expand_as(x), x)
    blur = torch.ones(3, 1, 3, 3) / 9
    soft = nn.functional.conv2d(nn.functional.pad(x, (1,) * 4,
                                                  mode="replicate"),
                                blur, groups=3)
    x = torch.where((torch.rand(n) < 0.5)[:, None, None, None], soft, x)
    return (x + 0.02 * torch.randn_like(x)).clamp(0, 1)


def few_shot(k, seed=SEED, batch=32):
    """A seeded loader of k training photos of each of the 10 classes,
    in [0, 1]: a small labelled set for a new product range."""
    train, valid, new, mean, std = raw_loaders()
    x, y = train.dataset.x, train.dataset.y
    g = torch.Generator().manual_seed(seed)
    pick = torch.cat([(y == c).nonzero().flatten()[
        torch.randperm(int((y == c).sum()), generator=g)[:k]]
        for c in range(10)])
    ds = torch.utils.data.TensorDataset(x[pick], y[pick])
    return loader(ds, min(batch, len(pick)), shuffle=True), valid


def fit_steps(model, train, steps, groups=None, lr=0.1, augment=None):
    """Chapter 7's recipe run for a fixed number of steps (batches),
    cycling through the loader. groups: optional parameter groups with
    their own peak rates (discriminative learning rates)."""
    params = groups if groups is not None else model.parameters()
    opt = torch.optim.SGD(params, lr=lr / 2, momentum=0.9,
                          weight_decay=5e-4)
    peaks = [g.get("lr", lr) for g in opt.param_groups] if groups else lr
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=peaks,
                                                total_steps=steps)
    model.train()
    done = 0
    while done < steps:
        for x, y in train:
            if augment is not None:
                x = augment(x)
            loss = nn.functional.cross_entropy(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            done += 1
            if done == steps:
                break
    return model


def pretrained_body(look=False):
    """A network trained on the supplier's drawings (8 classes): as drawn
    (Lab 2), or with studio_look (Lab 5). Loaded if saved, else trained
    (about three and a half minutes) and saved."""
    path = "supplier-look.pt" if look else "supplier-resnet.pt"
    train, check, mean, std = supplier_loaders()
    seed_all()
    model = nn.Sequential(Standardise(mean, std),
                          he_init(small_resnet(blocks=1)))
    model[1][-1] = nn.Linear(64, 8)
    if Path(path).exists():
        model.load_state_dict(torch.load(path, weights_only=True))
    else:
        aug = [studio_look] if look else []
        fit_steps(model, train, 1200,
                  augment=compose(*aug, zoom_shift, colour_jitter))
        torch.save(model.state_dict(), path)
    return model


def new_head(model, classes=10, freeze=False):
    """Replace the last Linear layer with a fresh one for `classes`
    classes; freeze=True stops every other weight from training."""
    for p in model.parameters():
        p.requires_grad = not freeze
    torch.manual_seed(SEED)
    model[1][-1] = nn.Linear(model[1][-1].in_features, classes)
    return model


def scratch_net():
    """Chapter 8's small network, untrained, behind a Standardise layer
    with the supplier's means and deviations (as the pretrained one)."""
    mean, std = supplier_loaders()[2:]
    seed_all()
    return nn.Sequential(Standardise(mean, std),
                         he_init(small_resnet(blocks=1)))


def discriminative(model, body_lr=0.01, head_lr=0.1):
    """Parameter groups: the last Linear layer at head_lr, every other
    trainable weight at body_lr."""
    head = list(model[1][-1].parameters())
    ids = {id(p) for p in head}
    body = [p for p in model.parameters()
            if id(p) not in ids and p.requires_grad]
    return [{"params": body, "lr": body_lr},
            {"params": head, "lr": head_lr}]


STEPS = 1000                                   # batches of 32 photos
AUGMENT = compose(zoom_shift, colour_jitter)   # Chapter 8's best


def transfer_net(k=25, path="ch09-transfer.pt"):
    """Lab 5's network: pretrained with studio_look, then every layer
    fine-tuned at Lab 4's best rate on k photos per class. Loaded if
    saved (k=25 only), else trained and, for k=25, saved."""
    few, valid = few_shot(k)
    model = new_head(pretrained_body(look=True))
    if k == 25 and Path(path).exists():
        model.load_state_dict(torch.load(path, weights_only=True))
    else:
        fit_steps(model, few, STEPS, augment=AUGMENT)
        if k == 25:
            torch.save(model.state_dict(), path)
    return model.eval(), valid


# ---- Chapter 10: localisation and segmentation

MISSED_GAP = 4.00     # a day of lost sales from an empty facing nobody saw
FALSE_ALARM = 0.50    # a staff member walks over to a full facing


def load_shelves():
    """Shelf photos (n, 64, 64, 3) as uint8 and gap masks (n, 64, 64):
    1 where a facing is empty."""
    d = np.load(fetch("shelves.npz"))
    return d["images"], d["masks"]


def shelf_split(n, seed=SEED):
    """'train' (2/3), 'valid' (1/6) or 'test' (1/6), at random."""
    return catalogue_split(n, seed)


def shelf_loaders(batch=16):
    """Seeded loaders of (photo in [0, 1], mask) pairs: train, valid and
    test; photos as (3, 64, 64), masks as (64, 64) floats."""
    images, masks = load_shelves()
    part = shelf_split(len(masks))
    out = []
    for p in ("train", "valid", "test"):
        x = torch.tensor(images[part == p], dtype=torch.float32)
        x = x.permute(0, 3, 1, 2) / 255
        m = torch.tensor(masks[part == p], dtype=torch.float32)
        ds = torch.utils.data.TensorDataset(x, m)
        out.append(loader(ds, batch if p == "train" else 250,
                          shuffle=(p == "train")))
    return out


def iou(a, b):
    """Intersection over union of two masks (any shapes, 0/1 or bool)."""
    a, b = a.bool(), b.bool()
    union = (a | b).sum().item()
    return (a & b).sum().item() / union if union else 1.0


def box_iou(p, q):
    """IoU of two boxes (x0, y0, x1, y1), edges included in the box."""
    w = min(p[2], q[2]) - max(p[0], q[0]) + 1
    h = min(p[3], q[3]) - max(p[1], q[1]) + 1
    inter = max(w, 0) * max(h, 0)
    area = lambda b: (b[2] - b[0] + 1) * (b[3] - b[1] + 1)
    return inter / (area(p) + area(q) - inter)


def down(c_in, c_out):
    """Two 3 x 3 convolutions with BatchNorm and ReLU, same size."""
    return nn.Sequential(*conv_bn(c_in, c_out), *conv_bn(c_out, c_out))


class UNet(nn.Module):
    """A small U-Net: two halvings down, two doublings up, with skip
    connections; one score per pixel (a gap's logit)."""

    def __init__(self, a=16, b=32, c=64, skips=True):
        super().__init__()
        self.skips = skips
        self.e1, self.e2, self.mid = down(3, a), down(a, b), down(b, c)
        self.u2 = nn.ConvTranspose2d(c, b, 2, stride=2)
        self.d2 = down(2 * b if skips else b, b)
        self.u1 = nn.ConvTranspose2d(b, a, 2, stride=2)
        self.d1 = down(2 * a if skips else a, a)
        self.out = nn.Conv2d(a, 1, 1)

    def forward(self, x):
        s1 = self.e1(x)                               # 64 x 64
        s2 = self.e2(nn.functional.max_pool2d(s1, 2))  # 32 x 32
        m = self.mid(nn.functional.max_pool2d(s2, 2))  # 16 x 16
        y = self.u2(m)
        y = self.d2(torch.cat([y, s2], 1) if self.skips else y)
        y = self.u1(y)
        y = self.d1(torch.cat([y, s1], 1) if self.skips else y)
        return self.out(y)[:, 0]                      # (N, 64, 64)


def dice_loss(logits, masks, eps=1.0):
    """1 - Dice coefficient of the predicted probabilities and the masks,
    over the whole batch."""
    p = torch.sigmoid(logits)
    inter = (p * masks).sum()
    return 1 - (2 * inter + eps) / (p.sum() + masks.sum() + eps)


def bce(logits, masks):
    """Pixel-wise binary cross-entropy."""
    return nn.functional.binary_cross_entropy_with_logits(logits, masks)


def fit_masks(model, train, epochs=15, lr=0.01, loss_fn=bce):
    """Adam with a one-cycle schedule for a per-pixel model."""
    opt = torch.optim.Adam(model.parameters(), lr=lr / 10)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=epochs * len(train))
    for _ in range(epochs):
        train_epoch(model, train, opt, loss_fn, sched)
    return model


@torch.no_grad()
def mask_iou(model, batches, threshold=0.5):
    """IoU of the predicted gap pixels (probability > threshold) with the
    true gaps, over all photos together."""
    model.eval()
    pred = torch.cat([torch.sigmoid(model(x)) > threshold
                      for x, _ in batches])
    true = torch.cat([m for _, m in batches])
    return iou(pred, true)


def gap_boxes(mask):
    """The gaps in one mask as boxes (x0, y0, x1, y1): each connected
    region of gap pixels is one gap."""
    from scipy import ndimage
    labels, n = ndimage.label(np.asarray(mask) > 0)
    return [(s[1].start, s[0].start, s[1].stop - 1, s[0].stop - 1)
            for s in ndimage.find_objects(labels)]


def largest_box(mask):
    """The box of the largest gap (by pixels), or None if there is none."""
    from scipy import ndimage
    labels, n = ndimage.label(np.asarray(mask) > 0)
    if n == 0:
        return None
    sizes = ndimage.sum(np.ones_like(labels), labels, range(1, n + 1))
    s = ndimage.find_objects(labels)[int(np.argmax(sizes))]
    return (s[1].start, s[0].start, s[1].stop - 1, s[0].stop - 1)


def box_net():
    """Convolutional stages, then four numbers in [0, 1]: a box's corners
    divided by 63. It flattens rather than averages, to keep where each
    feature is."""
    return nn.Sequential(*conv_bn(3, 16), nn.MaxPool2d(2),
                         *conv_bn(16, 32), nn.MaxPool2d(2),
                         *conv_bn(32, 32), nn.MaxPool2d(2),
                         nn.Flatten(), nn.Linear(32 * 8 * 8, 4),
                         nn.Sigmoid())


def match_gaps(pred_mask, true_mask, min_iou=0.5):
    """Gaps found, missed and false alarms in one photo: a true gap is
    found if a predicted gap overlaps it with box IoU >= min_iou."""
    pred, true = gap_boxes(pred_mask), gap_boxes(true_mask)
    used, found = set(), 0
    for t in true:
        best = max(((box_iou(p, t), k) for k, p in enumerate(pred)
                    if k not in used), default=(0, None))
        if best[0] >= min_iou:
            used.add(best[1])
            found += 1
    return found, len(true) - found, len(pred) - len(used)


def shelf_unet(path="ch10-unet.pt"):
    """Lab 4's U-Net: loaded if saved, else trained for 15 epochs with
    binary cross-entropy (about two minutes) and saved."""
    seed_all()
    model = he_init(UNet())
    if Path(path).exists():
        model.load_state_dict(torch.load(path, weights_only=True))
    else:
        fit_masks(model, shelf_loaders()[0])
        torch.save(model.state_dict(), path)
    return model.eval()


def drop_specks(mask, min_pixels):
    """Remove connected regions smaller than min_pixels from a 0/1 mask.
    (The narrowest real gap, 4 by 16 pixels, has 64.)"""
    from scipy import ndimage
    labels, n = ndimage.label(mask)
    sizes = np.bincount(labels.ravel())
    keep = sizes >= min_pixels
    keep[0] = False
    return keep[labels]


@torch.no_grad()
def gap_counts(model, batches, threshold=0.5, min_pixels=0):
    """Gaps found, missed and false alarms over all photos, after
    dropping predicted regions smaller than min_pixels."""
    model.eval()
    tot = np.zeros(3, dtype=int)
    for x, m in batches:
        pred = (torch.sigmoid(model(x)) > threshold).numpy()
        for p, t in zip(pred, m.numpy()):
            tot += match_gaps(drop_specks(p, min_pixels), t)
    return tuple(int(v) for v in tot)


# ---- Chapter 11: text as tensors

CALL_COST = 2.00       # a customer-care call to a reviewer
MISSED_UNHAPPY = 12.00  # an unhappy customer not called: likely lost spend
READ_COST = 0.25       # a person reads one review and decides
PAD, UNK = 0, 1        # token ids kept for padding and unknown words
TOKEN = re.compile(r"[a-z]+(?=n't)|n't|[a-z]+(?:-[a-z]+)*|[.!?,:]")


def tokenize(text):
    """Lower-case words and punctuation; "isn't" becomes "is", "n't"."""
    return TOKEN.findall(text.lower())


def load_reviews():
    """The 40,000 reviews, with 'unhappy' = 1 for one or two stars."""
    import pandas as pd
    df = pd.read_csv(fetch("reviews.csv"))
    df["unhappy"] = (df["stars"] <= 2).astype(int)
    return df


def review_split(n, seed=SEED):
    """'train' (3/4), 'valid' (1/8) or 'test' (1/8), at random."""
    order = np.random.default_rng(seed).permutation(n)
    part = np.empty(n, dtype=object)
    a, b = n * 3 // 4, n * 7 // 8
    part[order[:a]], part[order[a:b]], part[order[b:]] = \
        "train", "valid", "test"
    return part


def with_bigrams(text):
    """The tokens, then every pair of neighbours joined: "n't_good"."""
    t = tokenize(text)
    return t + [a + "_" + b for a, b in zip(t, t[1:])]


class Vocab:
    """Token <-> id for the tokens seen at least min_count times in the
    training texts; id 0 is padding, id 1 any unknown token. split turns
    a text into tokens (tokenize, or with_bigrams)."""

    def __init__(self, texts, min_count=2, split=tokenize):
        from collections import Counter
        self.split = split
        counts = Counter(t for x in texts for t in split(x))
        keep = sorted(t for t, c in counts.items() if c >= min_count)
        self.itos = ["<pad>", "<unk>"] + keep
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def encode(self, text):
        return [self.stoi.get(t, UNK) for t in self.split(text)]


def pad_batch(items):
    """Collate (ids, label) pairs into a padded (batch, longest) tensor
    of ids and a tensor of labels."""
    ids = [torch.tensor(i) for i, _ in items]
    x = nn.utils.rnn.pad_sequence(ids, batch_first=True, padding_value=PAD)
    return x, torch.tensor([y for _, y in items])


def review_loaders(batch=64, split=tokenize):
    """Seeded loaders of (padded ids, unhappy) for train, valid and test,
    and the vocabulary (built from the training reviews with split)."""
    df = load_reviews()
    part = review_split(len(df))
    vocab = Vocab(df.text[part == "train"], split=split)
    encode = vocab.encode
    out = []
    for p in ("train", "valid", "test"):
        d = df[part == p]
        items = [(encode(t), int(u)) for t, u in zip(d.text, d.unhappy)]
        g = torch.Generator().manual_seed(SEED)
        out.append(torch.utils.data.DataLoader(
            items, batch_size=batch if p == "train" else 1000,
            shuffle=(p == "train"), generator=g, collate_fn=pad_batch))
    return (*out, vocab)


class WordCounts(nn.Module):
    """Logistic regression on word counts: one learnt weight per token
    and class, summed over the review (an nn.EmbeddingBag)."""

    def __init__(self, n_tokens, classes=2):
        super().__init__()
        self.w = nn.EmbeddingBag(n_tokens, classes, mode="sum",
                                 padding_idx=PAD)
        self.b = nn.Parameter(torch.zeros(classes))

    def forward(self, x):
        return self.w(x) + self.b


class BagOfEmbeddings(nn.Module):
    """Average the embeddings of a review's tokens (padding masked out),
    then a small MLP."""

    def __init__(self, n_tokens, dim=32, hidden=64, classes=2):
        super().__init__()
        self.emb = nn.Embedding(n_tokens, dim, padding_idx=PAD)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(),
                                 nn.Linear(hidden, classes))

    def forward(self, x):
        mask = (x != PAD).unsqueeze(-1).float()        # (batch, len, 1)
        mean = (self.emb(x) * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.mlp(mean)


def fit_text(model, train, epochs=8, lr=0.01):
    """Adam with a one-cycle schedule, for the text models."""
    opt = torch.optim.Adam(model.parameters(), lr=lr / 10)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=epochs * len(train))
    for _ in range(epochs):
        train_epoch(model, train, opt, sched=sched)
    return model


def review_groups(texts):
    """Boolean masks of the reviews with negation, with "but", with the
    sarcastic openings, and the plain rest."""
    import pandas as pd
    t = pd.Series(list(texts))
    g = {"negation": t.str.contains(r"\bnot\b|n't").values,
         "but": t.str.contains(r"\bbut\b").values,
         "sarcasm": t.str.contains(
             r"^(?:Oh great|Perfect, just perfect|Lovely), ").values}
    g["plain"] = ~(g["negation"] | g["but"] | g["sarcasm"])
    return g


def call_cost(p_unhappy, y, threshold):
    """Cost per 1,000 reviews of calling every reviewer with p(unhappy)
    at least `threshold`: calls, plus unhappy reviewers not called."""
    call = p_unhappy >= threshold
    missed = int(((~call) & (y == 1)).sum())
    return (int(call.sum()) * CALL_COST + missed * MISSED_UNHAPPY) \
        / len(y) * 1000


# ---- Chapter 12: recurrent networks

def open_forget_gates(lstm, bias=3.0):
    """Start an LSTM's forget gates nearly open (sigmoid(3) = 0.95), so
    its memory and gradients last from the start of training."""
    h = lstm.hidden_size
    with torch.no_grad():
        for name, b in lstm.named_parameters():
            if name.startswith("bias_ih"):
                b[h:2 * h] = bias       # gate order in PyTorch: i, f, g, o
    return lstm


class Reader(nn.Module):
    """Embeddings, then a recurrent layer (nn.RNN, nn.LSTM or nn.GRU)
    reading the real tokens in order; its final state feeds a Linear
    layer. bidirectional=True adds a second pass from the end."""

    def __init__(self, n_tokens, cell=nn.LSTM, dim=32, hidden=64,
                 bidirectional=False, classes=2, forget_bias=None):
        super().__init__()
        self.emb = nn.Embedding(n_tokens, dim, padding_idx=PAD)
        self.rnn = cell(dim, hidden, batch_first=True,
                        bidirectional=bidirectional)
        self.out = nn.Linear(hidden * (2 if bidirectional else 1), classes)
        if forget_bias is not None:
            open_forget_gates(self.rnn, forget_bias)

    def forward(self, x):
        lengths = (x != PAD).sum(1).clamp(min=1)
        packed = nn.utils.rnn.pack_padded_sequence(
            self.emb(x), lengths, batch_first=True, enforce_sorted=False)
        _, h = self.rnn(packed)
        h = h[0] if isinstance(h, tuple) else h        # LSTM: (h, c)
        return self.out(torch.cat(list(h[-2 if self.rnn.bidirectional
                                         else -1:]), dim=1))


def fit_reader(model, train, epochs=8, lr=0.01, clip=1.0, log=None):
    """Adam with a one-cycle schedule and gradient clipping for the
    recurrent readers. log: a list that receives each step's gradient
    norm (measured before clipping)."""
    opt = torch.optim.Adam(model.parameters(), lr=lr / 10)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=epochs * len(train))
    model.train()
    for _ in range(epochs):
        for x, y in train:
            loss = nn.functional.cross_entropy(model(x), y)
            opt.zero_grad()
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(),
                                            clip or float("inf"))
            if log is not None:
                log.append(norm.item())
            opt.step()
            sched.step()
    return model


def memory_task(n, length, seed):
    """Sequences of random tokens 4-11 whose first token is 2 or 3; the
    label says which. Only a network that remembers the first token for
    `length` steps can get them right."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(4, 12, (n, length), generator=g)
    y = torch.randint(0, 2, (n,), generator=g)
    x[:, 0] = 2 + y
    return x, y


# ---- Chapter 13: temporal models for early warning and forecasting

CALL_OUT = 150.00       # a technician visits a fridge
FAILURE = 1500.00       # a fridge fails unwarned: spoiled stock and repair
WINDOW, EVERY = 144, 12  # look back 24 hours; check every 2 hours
SIGNALS = ["temp_c", "door_opens", "compressor"]


def load_fridges():
    """Readings every 10 minutes from 120 store fridges over 60 days."""
    import pandas as pd
    return pd.read_csv(fetch("fridges.csv.gz"), parse_dates=["time"])


def fridge_split(seed=SEED):
    """Fridge numbers for 'train' (80), 'valid' (20) and 'test' (20), by
    whole store: each store's four fridges (numbers 4s-3 to 4s) go to one
    side only, so no store's weather or habits are on two sides."""
    s = np.random.default_rng(seed).permutation(np.arange(1, 31))
    f = lambda stores: np.sort(np.concatenate(
        [np.arange(4 * t - 3, 4 * t + 1) for t in stores]))
    return {"train": f(s[:20]), "valid": f(s[20:25]), "test": f(s[25:])}


def fridge_windows(fridges, df=None):
    """For each fridge, a check every 2 hours while it is working: the
    last 24 hours of readings (WINDOW steps x 3 signals, scaled), and
    whether it fails within the next 24 hours. Returns x (n, 3, WINDOW),
    y (n,), and the fridge and step of each check."""
    df = load_fridges() if df is None else df
    scale = np.array([[5.0], [3.0], [1.0]])     # rough sizes of the signals
    xs, ys, who = [], [], []
    for f in fridges:
        d = df[df.fridge == f]
        sig = d[SIGNALS].to_numpy().T / scale
        failed, soon = d.failed.to_numpy(), d.fails_24h.to_numpy()
        for t in range(WINDOW, len(d), EVERY):
            if failed[t]:
                continue
            xs.append(sig[:, t - WINDOW + 1:t + 1])
            ys.append(soon[t])
            who.append((f, t))
    return (torch.tensor(np.stack(xs), dtype=torch.float32),
            torch.tensor(ys), np.array(who))


def window_features(x):
    """Hand-made summaries of each 24-hour window, for gradient boosting:
    the mean, spread and maximum of each signal over the whole day and
    over the last 6 hours, and the change between the first and last
    6 hours."""
    x = np.asarray(x)
    day, last, first = x, x[:, :, -36:], x[:, :, :36]
    cols = [day.mean(2), day.std(2), day.max(2), last.mean(2),
            last.std(2), last.mean(2) - first.mean(2)]
    return np.concatenate(cols, axis=1)


class SignalLSTM(nn.Module):
    """An LSTM over the 144 steps of 3 signals; the last state predicts
    failure within 24 hours (one logit per class)."""

    def __init__(self, hidden=32):
        super().__init__()
        self.rnn = open_forget_gates(nn.LSTM(3, hidden, batch_first=True))
        self.out = nn.Linear(hidden, 2)

    def forward(self, x):                     # x: (batch, 3, steps)
        _, (h, _) = self.rnn(x.transpose(1, 2))
        return self.out(h[-1])


class CausalConv(nn.Module):
    """A 1-D convolution that sees only the present and the past: the
    input is padded on the left only. dilation spreads the kernel's taps
    `dilation` steps apart."""

    def __init__(self, c_in, c_out, k=3, dilation=1):
        super().__init__()
        self.pad = (k - 1) * dilation
        self.conv = nn.Conv1d(c_in, c_out, k, dilation=dilation)

    def forward(self, x):
        return self.conv(nn.functional.pad(x, (self.pad, 0)))


class TCN(nn.Module):
    """A temporal convolutional network: causal convolutions with
    dilations 1, 2, 4, ..., each block residual; the last step's
    features predict failure within 24 hours."""

    def __init__(self, c=32, dilations=(1, 2, 4, 8, 16, 32), k=3):
        super().__init__()
        self.inp = nn.Conv1d(3, c, 1)
        self.blocks = nn.ModuleList(
            nn.Sequential(CausalConv(c, c, k, d), nn.ReLU())
            for d in dilations)
        self.out = nn.Linear(c, 2)
        self.reach = 1 + (k - 1) * sum(dilations)   # steps it can see

    def forward(self, x):
        h = self.inp(x)
        for b in self.blocks:
            h = h + b(h)
        return self.out(h[:, :, -1])


def fit_signals(model, x, y, epochs=10, lr=3e-3):
    """Adam with a one-cycle schedule and clipping, on the fridge
    windows, in batches of 256."""
    batches = loader(torch.utils.data.TensorDataset(x, y), 256,
                     shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr / 10)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=epochs * len(batches))
    for _ in range(epochs):
        train_epoch(model, batches, opt, sched=sched, clip=1.0)
    return model


def warning_cost(p, who, df, threshold):
    """Replay the checks in time order, fridge by fridge: call out a
    technician when p >= threshold, at most once per fridge per 24 hours.
    A failure is caught if a call-out came in the 24 hours before it.
    Returns the cost, call-outs, failures caught and failures missed."""
    calls = caught = missed = 0
    for f in np.unique(who[:, 0]):
        steps = who[who[:, 0] == f, 1]
        probs = p[who[:, 0] == f]
        out, last = [], -10**9
        for s, q in zip(steps, probs):
            if q >= threshold and s - last >= WINDOW:
                out.append(s)
                last = s
        fail = df[df.fridge == f].failed.to_numpy()
        starts = np.flatnonzero(np.diff(fail) == 1) + 1
        for e in starts:
            if any(e - WINDOW <= s < e for s in out):
                caught += 1
            else:
                missed += 1
        calls += len(out)
    return calls * CALL_OUT + missed * FAILURE, calls, caught, missed


TEST_START = "2026-04-01"     # Book 5, Chapter 17's test period
LAGS = [7, 14, 21, 28, 364]   # only values known a week ahead
CALENDAR = ["weekday", "day_of_year", "month", "day", "store"]
KNOWN = ["promo", "public_holiday", "school_holiday", "max_temp_c"]
FORECAST_FEATURES = ([f"lag{k}" for k in LAGS]
                     + ["same_day_4wk", "mean_28d"] + CALENDAR + KNOWN)


def sales_table():
    """Book 5's store_sales.csv with its forecasting columns (Book 5,
    Chapter 17): units 7, 14, 21, 28 and 364 days earlier, their 4-week
    same-weekday average, a 28-day average ending a week before, and
    calendar columns. Every column is known a week ahead."""
    import pandas as pd
    f = DATA5 / "store_sales.csv"
    if not f.exists():
        DATA5.mkdir(exist_ok=True)
        urllib.request.urlretrieve(URL5 + "store_sales.csv", f)
    s = pd.read_csv(f, parse_dates=["date"])
    s = s.sort_values(["store_id", "date"]).reset_index(drop=True)
    g = s.groupby("store_id")["units"]
    for k in LAGS:
        s[f"lag{k}"] = g.shift(k)
    s["same_day_4wk"] = s[["lag7", "lag14", "lag21", "lag28"]].mean(axis=1)
    s["mean_28d"] = g.transform(lambda x: x.shift(7).rolling(28).mean())
    s["weekday"] = s["date"].dt.day_of_week
    s["day_of_year"] = s["date"].dt.day_of_year
    s["month"] = s["date"].dt.month
    s["day"] = s["date"].dt.day
    s["store"] = s["store_id"].str[1:].astype(int)
    return s


def wape(actual, forecast):
    """Weighted absolute percentage error (Book 5, Chapter 17)."""
    actual = np.asarray(actual, float)
    return float(np.abs(actual - np.asarray(forecast)).sum() / actual.sum())


def demand_boosting():
    """Book 5's LightGBM for counts: Poisson loss, one model for all
    stores."""
    from lightgbm import LGBMRegressor
    return LGBMRegressor(objective="poisson", n_estimators=600,
                         learning_rate=0.03, num_leaves=31,
                         random_state=SEED, verbose=-1, n_jobs=1)


class DemandNet(nn.Module):
    """An MLP on the forecasting columns (standardised), with a learnt
    embedding for each store and each weekday; it predicts log units,
    trained with a Poisson loss."""

    def __init__(self, n_num, stores=13, hidden=64):
        super().__init__()
        self.store = nn.Embedding(stores, 4)
        self.day = nn.Embedding(7, 3)
        self.mlp = nn.Sequential(nn.Linear(n_num + 7, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, 1))

    def forward(self, x):                      # x: numbers, store, weekday
        num, store, day = x[:, :-2], x[:, -2].long(), x[:, -1].long()
        z = torch.cat([num, self.store(store), self.day(day)], 1)
        return self.mlp(z)[:, 0]               # log of expected units


def fridge_boosting():
    """LightGBM on window_features: Book 5's way with a time series."""
    from lightgbm import LGBMClassifier
    return LGBMClassifier(n_estimators=300, learning_rate=0.05,
                          num_leaves=31, random_state=SEED, verbose=-1,
                          n_jobs=1)


def fridge_tcn(x, y, path="ch13-tcn.pt"):
    """Lab 4's TCN: loaded if saved, else trained on (x, y) for 10
    epochs (about four minutes) and saved."""
    seed_all()
    model = TCN()
    if Path(path).exists():
        model.load_state_dict(torch.load(path, weights_only=True))
    else:
        fit_signals(model, x, y)
        torch.save(model.state_dict(), path)
    return model.eval()


def scores(y, p):
    """ROC AUC and average precision (the area under the precision-
    recall curve) of predicted probabilities p for labels y."""
    from sklearn.metrics import average_precision_score, roc_auc_score
    return roc_auc_score(y, p), average_precision_score(y, p)


# ---- Chapter 14: attention and the Transformer encoder

def attention(q, k, v, mask=None):
    """Scaled dot-product attention: softmax(q k^T / sqrt(d)) v. mask:
    True where a key may be attended to (False for padding). Returns the
    outputs and the attention weights."""
    scores = q @ k.transpose(-2, -1) / q.shape[-1] ** 0.5
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    w = torch.softmax(scores, dim=-1)
    return w @ v, w


def sinusoidal_positions(n, d):
    """The Transformer paper's fixed positional encodings: sines and
    cosines of the position at d/2 geometrically spaced frequencies."""
    pos = torch.arange(n).unsqueeze(1).float()
    freq = torch.exp(-torch.arange(0, d, 2).float() * np.log(10000) / d)
    pe = torch.zeros(n, d)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * freq), torch.cos(pos * freq)
    return pe


class ReviewEncoder(nn.Module):
    """Embeddings plus positions, a stack of Transformer encoder layers
    with a padding mask, then the mean of the real tokens' outputs into
    a Linear layer. positions=False leaves the model order-blind."""

    def __init__(self, n_tokens, d=32, heads=4, layers=2, ff=64,
                 max_len=64, positions=True, classes=2):
        super().__init__()
        self.emb = nn.Embedding(n_tokens, d, padding_idx=PAD)
        self.register_buffer("pe", sinusoidal_positions(max_len, d))
        self.positions = positions
        layer = nn.TransformerEncoderLayer(d, heads, ff, dropout=0.0,
                                           batch_first=True)
        self.enc = nn.TransformerEncoder(layer, layers,
                                         enable_nested_tensor=False)
        self.out = nn.Linear(d, classes)

    def forward(self, x):
        pad = x == PAD                              # True = ignore
        h = self.emb(x)
        if self.positions:
            h = h + self.pe[:x.shape[1]]
        h = self.enc(h, src_key_padding_mask=pad)
        keep = (~pad).unsqueeze(-1).float()
        return self.out((h * keep).sum(1) / keep.sum(1).clamp(min=1))


@torch.no_grad()
def attention_map(model, ids, layer=0):
    """The attention weights (averaged over heads) of one encoder layer
    for one review: row i says how much position i attends to each
    position."""
    model.eval()
    x = torch.tensor([ids])
    h = model.emb(x) + (model.pe[:x.shape[1]] if model.positions else 0)
    for i, lay in enumerate(model.enc.layers):
        if i == layer:
            _, w = lay.self_attn(h, h, h, need_weights=True,
                                 average_attn_weights=True)
            return w[0]
        h = lay(h)


def review_scores():
    """The true sentiment score behind each review, regenerated by the
    published data script (make_data.py) from its seed."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("make_data",
                                                  fetch("make_data.py"))
    md = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(md)
    return md.review_scores()


def best_possible(scores):
    """p(unhappy) for a reader that knows each review's true score: the
    stars add noise N(0, 0.45) to 3 + 1.1 x score, so p = Phi((-0.5 -
    1.1 x score) / 0.45)."""
    from scipy.stats import norm
    return norm.cdf((-0.5 - 1.1 * np.asarray(scores)) / 0.45)


# ---- Chapter 15: debugging neural networks

def docket_arrays(part="train"):
    """Flattened docket images in [0, 1] and labels for one part of the
    writer split, as tensors."""
    images, labels, writer = load_dockets()
    m = writer_split(writer) == part
    return as_tensors(images[m], labels[m])


def overfit_one_batch(model, x, y, steps=200, lr=0.01,
                      loss_fn=nn.functional.cross_entropy, step=None):
    """Train on one small batch only and return the loss every 50 steps;
    a healthy model and training step drive it close to 0. step: a
    replacement training step (to test a buggy one)."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    trace = []
    for i in range(steps + 1):
        if step is None:
            loss = loss_fn(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        else:
            loss = step(model, opt, x, y)
        if i % 50 == 0:
            trace.append(round(loss.item(), 3))
    return trace


def dead_fraction(model, x):
    """For every ReLU, the share of its units that output 0 for every
    example in x: units that no longer learn."""
    out = []
    hooks = [m.register_forward_hook(
        lambda m, i, o: out.append((o.reshape(len(o), -1) > 0)
                                   .any(0).float().mean().item()))
        for m in model.modules() if isinstance(m, nn.ReLU)]
    with torch.no_grad():
        model(x)
    for h in hooks:
        h.remove()
    return [round(1 - a, 3) for a in out]


def first_nonfinite(model, x):
    """The name of the first module (in the order they run) whose output
    contains NaN or infinity, or None."""
    bad = []
    hooks = [m.register_forward_hook(
        lambda m, i, o, n=n: bad.append(n)
        if torch.is_tensor(o) and not torch.isfinite(o).all() else None)
        for n, m in model.named_modules() if n]
    with torch.no_grad():
        model(x)
    for h in hooks:
        h.remove()
    return bad[0] if bad else None


def image_hashes(x, decimals=1):
    """A hash of each image after rounding, to find exact and near
    duplicates between two sets."""
    r = torch.round(x * 10 ** decimals).to(torch.int16)
    return [hash(row.numpy().tobytes()) for row in r]



# ---- Chapter 16: tuning and fair experiments

def mlp(hidden=128, dropout=0.0):
    """784 pixels -> hidden ReLU units (with dropout) -> 10 scores."""
    return nn.Sequential(nn.Linear(784, hidden), nn.ReLU(),
                         nn.Dropout(dropout), nn.Linear(hidden, 10))


def train_mlp(x, y, cfg, epochs=5, seed=SEED, init_seed=None):
    """Train mlp(cfg) and return it in eval mode. cfg: lr, and optionally
    hidden, dropout, wd (weight decay), opt ("sgd" or "adam"), batch.
    seed sets the data order and dropout; init_seed the starting
    weights (default: seed)."""
    torch.manual_seed(seed if init_seed is None else init_seed)
    model = mlp(cfg.get("hidden", 128), cfg.get("dropout", 0.0))
    torch.manual_seed(seed)
    order_gen = torch.Generator().manual_seed(seed)
    make = torch.optim.Adam if cfg.get("opt") == "adam" else \
        torch.optim.SGD
    opt = make(model.parameters(), lr=cfg["lr"],
               weight_decay=cfg.get("wd", 0.0))
    b = cfg.get("batch", 128)
    model.train()
    for _ in range(epochs):
        order = torch.randperm(len(x), generator=order_gen)
        for i in range(0, len(x), b):
            idx = order[i:i + b]
            loss = nn.functional.cross_entropy(model(x[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


def right_mask(model, x, y):
    """True where the model reads the example correctly."""
    with torch.no_grad():
        return (model(x).argmax(1) == y).numpy()


def valid_halves(seed=SEED):
    """The validation writers split in two at random, as two (x, y)
    pairs: one to tune on and one to check the winner on."""
    images, labels, writer = load_dockets()
    m = writer_split(writer) == "valid"
    ws = np.unique(writer[m])
    a = np.random.default_rng(seed).permutation(ws)[:len(ws) // 2]
    first = m & np.isin(writer, a)
    second = m & ~np.isin(writer, a)
    return (as_tensors(images[first], labels[first]),
            as_tensors(images[second], labels[second]))


def sample_config(rng):
    """One random configuration from the search space."""
    return {"lr": float(10 ** rng.uniform(-3, 0)),
            "wd": float(10 ** rng.uniform(-6, -2)),
            "hidden": int(rng.choice([32, 64, 128, 256, 512])),
            "dropout": float(rng.uniform(0, 0.5))}


def mean_ci(values, level=0.95):
    """Mean and the half-width of its confidence interval (t)."""
    from scipy.stats import t
    v = np.asarray(values, dtype=float)
    half = t.ppf(0.5 + level / 2, len(v) - 1) * v.std(ddof=1) \
        / np.sqrt(len(v))
    return v.mean(), half


def paired_bootstrap(right_a, right_b, reps=2000, seed=SEED):
    """95% interval for (B's correct - A's correct) on the same
    examples, resampling the examples."""
    rng = np.random.default_rng(seed)
    d = right_b.astype(int) - right_a.astype(int)
    sums = [d[rng.integers(0, len(d), len(d))].sum()
            for _ in range(reps)]
    return np.percentile(sums, [2.5, 97.5])


# ---- Chapter 17: speed and hardware

def macs(model, x):
    """Multiply-adds for one example, by layer type (Conv2d, Linear),
    counted with forward hooks."""
    counts = {}

    def hook(m, i, o):
        if isinstance(m, nn.Conv2d):
            k = m.in_channels // m.groups * m.kernel_size[0] \
                * m.kernel_size[1]
            n = o[0].numel() * k
        else:
            n = m.in_features * m.out_features
        name = type(m).__name__
        counts[name] = counts.get(name, 0) + n
    hooks = [m.register_forward_hook(hook) for m in model.modules()
             if isinstance(m, (nn.Conv2d, nn.Linear))]
    model.eval()
    with torch.no_grad():
        model(x[:1])
    for h in hooks:
        h.remove()
    return counts


def step_times(model, batches, steps=20, lr=0.05):
    """Seconds spent getting batches, in the forward pass, the backward
    pass and the optimiser step, over `steps` training steps."""
    import time
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    t = {"data": 0.0, "forward": 0.0, "backward": 0.0, "step": 0.0}
    it = iter(batches)
    model.train()
    for _ in range(steps):
        a = time.perf_counter()
        x, y = next(it)
        b = time.perf_counter()
        loss = nn.functional.cross_entropy(model(x), y)
        c = time.perf_counter()
        opt.zero_grad()
        loss.backward()
        d = time.perf_counter()
        opt.step()
        e = time.perf_counter()
        for k, v in zip(t, (b - a, c - b, d - c, e - d)):
            t[k] += v
    return t


def photos_per_second(model, x, train=False, reps=3):
    """How many examples a second the model handles: a forward pass, or
    with train=True a forward and backward pass. The best of `reps`,
    after one untimed pass to warm up."""
    import time
    best = float("inf")
    for r in range(reps + 1):
        t = time.perf_counter()
        if train:
            model.train()
            nn.functional.cross_entropy(
                model(x), torch.zeros(len(x), dtype=torch.long)).backward()
        else:
            model.eval()
            with torch.no_grad():
                model(x)
        if r > 0:
            best = min(best, time.perf_counter() - t)
    return len(x) / best


def fit_student(student, train, teacher=None, epochs=5, lr=0.1, T=4.0,
                alpha=0.5):
    """fit_photos for a small network. With a teacher, the loss mixes
    cross-entropy on the labels (weight alpha) with the KL divergence
    from the teacher's softened probabilities at temperature T
    (knowledge distillation)."""
    opt = torch.optim.SGD(student.parameters(), lr=lr / 2, momentum=0.9,
                          weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=epochs * len(train))
    student.train()
    for _ in range(epochs):
        for x, y in train:
            out = student(x)
            loss = nn.functional.cross_entropy(out, y)
            if teacher is not None:
                with torch.no_grad():
                    soft = torch.softmax(teacher(x) / T, 1)
                kl = nn.functional.kl_div(
                    torch.log_softmax(out / T, 1), soft,
                    reduction="batchmean")
                loss = alpha * loss + (1 - alpha) * T * T * kl
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    return student.eval()


# ---- Chapter 18: uncertainty and unfamiliar inputs

def as_photos(images):
    """Colour photos (n, 32, 32, 3) in 0-255, standardised with the
    catalogue's training means and deviations, as a tensor."""
    imgs, labels = load_catalogue()
    tr = torch.tensor(imgs[catalogue_split(len(labels)) == "train"],
                      dtype=torch.float32) / 255
    mean, std = tr.mean(dim=(0, 1, 2)), tr.std(dim=(0, 1, 2))
    return Photos(images, np.zeros(len(images)), mean, std).x


def unfamiliar(n=1000, seed=SEED):
    """Inputs the catalogue model was never meant to see, as 0-255
    colour photos: docket scans (dark ink on white, padded to 32 by 32)
    and whole shelf photos (64 by 64, halved)."""
    rng = np.random.default_rng(seed)
    dockets = load_dockets()[0]
    d = 255 - dockets[rng.choice(len(dockets), n, replace=False)]
    d = np.pad(d, ((0, 0), (2, 2), (2, 2)), constant_values=255)
    d = np.repeat(d[..., None], 3, axis=3)
    s = load_shelves()[0][rng.choice(1500, n, replace=False)]
    s = s.reshape(n, 32, 2, 32, 2, 3).mean(axis=(2, 4)).astype(np.uint8)
    return {"docket scans": d, "shelf photos": s}


@torch.no_grad()
def logits_of(model, x, batch=500):
    """The model's raw outputs for a tensor of inputs, in eval mode."""
    model.eval()
    return torch.cat([model(x[i:i + batch])
                      for i in range(0, len(x), batch)])


def reliability(conf, right, bins=10):
    """Rows of (low, high, count, mean confidence, accuracy) for equal
    confidence bins, and the expected calibration error (ECE)."""
    conf, right = np.asarray(conf), np.asarray(right, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    rows, ece = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum():
            rows.append((lo, hi, int(m.sum()), conf[m].mean(),
                         right[m].mean()))
            ece += m.mean() * abs(conf[m].mean() - right[m].mean())
    return rows, ece


def fit_temperature(logits, y):
    """The temperature T that minimises the cross-entropy of
    softmax(logits / T) on held-out examples (temperature scaling)."""
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)

    def closure():
        opt.zero_grad()
        loss = nn.functional.cross_entropy(logits / log_t.exp(), y)
        loss.backward()
        return loss
    opt.step(closure)
    return log_t.exp().item()


def distance_scorer(body, x_train, y_train, classes=10):
    """Fit class means and one shared covariance to the training
    examples' features (the output of `body`, the network without its
    last layer). Returns a function giving each input's smallest
    squared Mahalanobis distance to a class mean: large = unfamiliar."""
    f = logits_of(body, x_train).numpy()
    y = np.asarray(y_train)
    means = np.stack([f[y == c].mean(0) for c in range(classes)])
    centred = f - means[y]
    cov = centred.T @ centred / len(f) + 1e-3 * np.eye(f.shape[1])
    prec = np.linalg.inv(cov)

    def score(x):
        d = logits_of(body, x).numpy()[:, None, :] - means[None]
        return np.einsum("nki,ij,nkj->nk", d, prec, d).min(1)
    return score


def conformal_sets(cal_probs, cal_y, probs, alpha=0.1):
    """Split conformal prediction. A calibration photo's score is 1 minus
    its probability for the true class; the cut is the k-th smallest
    score, k = ceil((n + 1)(1 - alpha)). If k > n, n is too small for
    this alpha and every set holds every class. Sets then contain the true
    class at least 1 - alpha of the time, on average over photos that are
    exchangeable with the calibration photos (not for each class).
    Returns the sets (a boolean matrix) and the cut q."""
    n = len(cal_y)
    scores = 1 - cal_probs[torch.arange(n), cal_y]
    k = int(np.ceil((n + 1) * (1 - alpha)))
    if k > n:
        return torch.ones(probs.shape, dtype=torch.bool), 1.0
    q = torch.sort(scores).values[k - 1].item()
    return probs >= 1 - q, q


def fresh_photos():
    """4,000 later photos from the old studio, labelled for calibration
    and never used to train or choose a model: 'cal' (2,000) to calibrate
    with and 'check' (2,000) to check on. Chapter 7's test photos stay
    in its vault."""
    images, labels = load_catalogue("catalogue_fresh.npz")
    return {"cal": (images[:2000], labels[:2000]),
            "check": (images[2000:], labels[2000:])}


# ---- Chapter 19: capstone

def newstudio_split(seed=19):
    """Indices of the 2,000 development photos from the new studio: 1,000
    to train on and 1,000 to choose with. The final test is a later,
    separate batch (final_photos), not a part of these."""
    perm = np.random.default_rng(seed).permutation(2000)
    return {"train": perm[:1000], "valid": perm[1000:]}


def raw_photos(images):
    """Colour photos (n, 32, 32, 3) in 0-255 as (n, 3, 32, 32) tensors in
    [0, 1], the input of Chapter 8's networks."""
    return torch.tensor(images, dtype=torch.float32).permute(0, 3, 1,
                                                              2) / 255


def body_of(model):
    """Chapter 8's network (Standardise, then a ResNet) without its last
    Linear layer: the features for the distance check."""
    return nn.Sequential(model[0], *model[1][:-1])


def fine_tune(seed, epochs=3, lr=0.02, n_new=1000, control=False):
    """Chapter 8's robust network, fine-tuned with its augmentation on
    n_new labelled new-studio training photos and 1,000 old-studio
    photos. With control=True, the new-studio photos are replaced by
    1,000 other old-studio photos: the same training, without the new
    photos. Loaded if saved as ch19-tuned-{seed}.pt (ch19-control-...,
    -{n_new} for fewer photos), else trained (about half a minute)."""
    model = catalogue_robust()[0]
    tag = "" if n_new == 1000 else f"-{n_new}"
    path = Path(f"ch19-{'control' if control else 'tuned'}-{seed}{tag}.pt")
    if path.exists():
        model.load_state_dict(torch.load(path, weights_only=True))
        return model.eval()
    new_images, new_labels = load_catalogue("catalogue_newstudio.npz")
    images, labels = load_catalogue()
    old = np.where(catalogue_split(len(labels)) == "train")[0]
    o = np.random.default_rng(seed).choice(old, 2000, replace=False)
    t = newstudio_split()["train"][:n_new]
    if control:
        x, y = images[o[:1000 + n_new]], labels[o[:1000 + n_new]]
    else:
        x = np.concatenate([new_images[t], images[o[:1000]]])
        y = np.concatenate([new_labels[t], labels[o[:1000]]])
    x, y = raw_photos(x), torch.tensor(y)
    seed_all(seed)
    batches = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(x, y), batch_size=64, shuffle=True,
        generator=torch.Generator().manual_seed(seed))
    fit_augmented(model, batches, epochs, lr,
                  compose(zoom_shift, colour_jitter))
    torch.save(model.state_dict(), path)
    return model.eval()


def best_threshold(conf, pred, y, grid=(0.5, 0.6, 0.7, 0.8, 0.9, 0.95,
                                        0.98, 0.99)):
    """The filing threshold with the lowest cost per 1,000, and that
    cost."""
    costs = [filing_cost(conf, pred, y, t)[0] for t in grid]
    i = int(np.argmin(costs))
    return grid[i], costs[i]


def cost_interval(conf, pred, y, threshold, reps=2000, seed=SEED):
    """95% bootstrap interval for the cost per 1,000, resampling the
    photos."""
    rng = np.random.default_rng(seed)
    n = len(y)
    costs = []
    for _ in range(reps):
        i = rng.integers(0, n, n)
        costs.append(filing_cost(conf[i], pred[i], y[i], threshold)[0])
    return np.percentile(costs, [2.5, 97.5])


def familiarity(model, keep=0.95):
    """For a fine-tuned network: a function that says which raw photos
    are familiar, by feature distance from the old and new training
    photos, with the cut that keeps `keep` of the new valid photos."""
    new_images, new_labels = load_catalogue("catalogue_newstudio.npz")
    images, labels = load_catalogue()
    old = catalogue_split(len(labels)) == "train"
    split = newstudio_split()
    t = split["train"]
    distance = distance_scorer(
        body_of(model),
        raw_photos(np.concatenate([images[old], new_images[t]])),
        np.concatenate([labels[old], new_labels[t]]))
    valid = raw_photos(new_images[split["valid"]])
    cut = np.quantile(distance(valid), keep)
    return lambda x: distance(x) <= cut


def final_photos():
    """The final test: 1,000 later photos from the new studio, a separate
    batch that no chapter opens before Chapter 19, Lab 6."""
    return load_catalogue("catalogue_newstudio_final.npz")


def final_strays(n=50, seed=1919):
    """Stray uploads for the final test, none seen before: n docket scans
    and n shelf photos that unfamiliar() never draws with its usual seed,
    and n camera faults (dark, washed-out or noisy frames), a kind never
    used to design the check. As 0-255 colour photos."""
    dockets, shelves = load_dockets()[0], load_shelves()[0]
    seen_d, seen_s = set(), set()
    for m in (1000, 200):                   # unfamiliar(m) draws these
        r = np.random.default_rng(SEED)
        seen_d |= set(r.choice(len(dockets), m, replace=False).tolist())
        seen_s |= set(r.choice(1500, m, replace=False).tolist())
    rng = np.random.default_rng(seed)
    d = rng.choice(sorted(set(range(len(dockets))) - seen_d), n, False)
    s = rng.choice(sorted(set(range(1500)) - seen_s), n, False)
    d = np.pad(255 - dockets[d], ((0, 0), (2, 2), (2, 2)),
               constant_values=255)
    s = shelves[s].reshape(n, 32, 2, 32, 2, 3).mean(axis=(2, 4))
    lo, hi = np.array([[0, 30], [215, 255], [0, 255]])[rng.integers(0, 3,
                                                                   n)].T
    f = rng.uniform(lo[:, None, None, None], hi[:, None, None, None],
                    (n, 32, 32, 3))
    return {"docket scans": np.repeat(d[..., None], 3, axis=3),
            "shelf photos": s.astype(np.uint8),
            "camera faults": f.astype(np.uint8)}


def photo_costs(conf, pred, y, threshold):
    """The cost of each photo in dollars: sorting by a person (with their
    own errors) if the model is less than `threshold` sure, a misfile if
    it files the photo wrongly (a stray, label -1, is always wrong),
    nothing if it files it rightly. Its mean times 1,000 is filing_cost."""
    ok = np.asarray(conf) >= threshold
    person = SORT_COST + HUMAN_ERROR * MISFILE_COST
    return np.where(ok, np.where(np.asarray(pred) != np.asarray(y),
                                 MISFILE_COST, 0.0), person)
