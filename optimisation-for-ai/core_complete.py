"""Helpers for Book 4, Chapter 7: the capstone. The labs import this
module. The Northstar data, text and search helpers come from Book 3
(Chapters 8 and 14), unchanged; then the helpers of Chapters 0 to 6;
Chapter 7's helpers come last."""

import math
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

DATA = Path("data")
URL = ("https://raw.githubusercontent.com/Muhammads786/"
       "practical-math-ml-books/main/optimisation-for-ai/data/")


def load(name):
    """Load one Northstar table as a DataFrame."""
    f = DATA / f"{name}.csv"
    return pd.read_csv(f if f.exists() else URL + f"{name}.csv")


def normalise(text):
    """Lower case, letters, digits and single spaces only (Chapter 5)."""
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", text.lower()).split())


def tfidf(docs):
    """TF-IDF vectors (Book 1): word counts weighted by log(N / df),
    each row scaled to length 1. Returns the matrix and the vocabulary."""
    vocab = sorted({w for d in docs for w in d.split()})
    ix = {w: i for i, w in enumerate(vocab)}
    T = np.zeros((len(docs), len(vocab)))
    for r, d in enumerate(docs):
        for w, n in Counter(d.split()).items():
            T[r, ix[w]] = n
    idf = np.log(len(docs) / (T > 0).sum(0))
    T = T * idf
    return T / np.linalg.norm(T, axis=1, keepdims=True), vocab, idf


def help_pages():
    """The help pages: page ids, titles and each page's sentences."""
    h = load("helpdesk")
    ids = list(dict.fromkeys(h["page_id"]))
    titles = [h[h["page_id"] == p]["title"].iloc[0] for p in ids]
    sents = [h[h["page_id"] == p]["sentence"].tolist() for p in ids]
    return ids, titles, sents


def help_questions():
    """The customers' questions, with the page and sentence that answer
    each one; page '' when no page answers it."""
    q = load("questions").fillna("")
    sn = [int(x) if x != "" else -1 for x in q["sentence_no"]]
    return q["question"].tolist(), q["page_id"].tolist(), sn


def vectorise(texts, vocab, idf):
    """TF-IDF vectors for new texts, with an index's vocabulary and idf
    weights; words the index has never seen are ignored."""
    ix = {w: i for i, w in enumerate(vocab)}
    V = np.zeros((len(texts), len(vocab)))
    for r, t in enumerate(texts):
        for w, n in Counter(normalise(t).split()).items():
            if w in ix:
                V[r, ix[w]] = n
    V = V * idf
    size = np.linalg.norm(V, axis=1, keepdims=True)
    return V / np.where(size == 0, 1, size)


def stem(text):
    """normalise(), then a crude stemmer: cut one ending (-ing, -ed, -es,
    -s) from words long enough to keep 3 letters, so 'refunds' and
    'refund' become the same word. Real stemmers know more rules."""
    out = []
    for w in normalise(text).split():
        for end in ("ing", "ed", "es", "s"):
            if len(w) > len(end) + 2 and w.endswith(end):
                w = w[: -len(end)]
                break
        out.append(w)
    return " ".join(out)


# ---- Chapter 0: measuring speed fairly ----

def search_loop(question, texts, vocab, idf):
    """Book 3's page search written the slow way: for each page, count its
    words, weight them, and compute the cosine with the question one word
    at a time. Returns the page numbers, best first."""
    q = Counter(stem(question).split())
    ix = {w: i for i, w in enumerate(vocab)}
    qv = {w: n * idf[ix[w]] for w, n in q.items() if w in ix}
    qn = sum(v * v for v in qv.values()) ** 0.5 or 1.0
    scores = []
    for t in texts:
        c = Counter(t.split())
        pv = {w: n * idf[ix[w]] for w, n in c.items()}
        pn = sum(v * v for v in pv.values()) ** 0.5
        dot = sum(v * pv.get(w, 0.0) for w, v in qv.items())
        scores.append(dot / (qn * pn))
    return sorted(range(len(texts)), key=lambda p: (-scores[p], p))


def search_matrix(question, T, vocab, idf):
    """The same search as one matrix product (Book 3, Chapter 14)."""
    s = T @ vectorise([stem(question)], vocab, idf)[0]
    return list(np.argsort(-s, kind="stable"))


def time_it(f, repeat=20, warmup=0):
    """Run f() `warmup` times untimed, then `repeat` times, timing each run
    with the computer's most precise clock. Returns the times in seconds."""
    for _ in range(warmup):
        f()
    out = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        f()
        out.append(time.perf_counter() - t0)
    return np.array(out)


def ms(seconds):
    """Seconds as milliseconds, for printing: 0.0123 -> '12.3 ms'."""
    x = seconds * 1000
    return f"{x:.3g} ms" if x < 1000 else f"{x:,.0f} ms"


def interleave(fa, fb, rounds=30, warmup=3):
    """Time fa and fb in alternating order (a, b, b, a, a, b, ...), so that
    anything that drifts during the test, such as the machine's speed or
    other programs, affects both equally. Returns two arrays of seconds."""
    for _ in range(warmup):
        fa()
        fb()
    ta, tb = [], []
    for r in range(rounds):
        for f, store in (((fa, ta), (fb, tb)) if r % 2 == 0
                         else ((fb, tb), (fa, ta))):
            t0 = time.perf_counter()
            f()
            store.append(time.perf_counter() - t0)
    return np.array(ta), np.array(tb)


def ratio_interval(ta, tb, reps=2000, seed=0):
    """A bootstrap interval (Book 2) for the ratio of median times
    median(ta) / median(tb), resampling the paired rounds."""
    rng = np.random.default_rng(seed)
    n = len(ta)
    r = []
    for _ in range(reps):
        k = rng.integers(0, n, n)
        r.append(np.median(ta[k]) / np.median(tb[k]))
    return np.percentile(r, [2.5, 97.5])


# Chapter 1: numbers inside the machine

def month_of_orders(n=2_000_000, seed=1):
    """A month of Northstar order amounts in whole cents (int64): typical
    order about $60, a long tail of large ones. Whole cents add exactly."""
    rng = np.random.default_rng(seed)
    dollars = np.exp(rng.normal(math.log(60), 0.7, n))
    return np.round(dollars * 100).astype(np.int64)


def running_total(x):
    """Add the numbers one at a time, in order, in x's own precision, as
    a simple loop `total = total + amount` would; np.cumsum does exactly
    that, quickly. Returns the final total."""
    return np.cumsum(x)[-1]


def softmax_naive(z):
    """Softmax straight from the formula: exp(z) / sum(exp(z))."""
    e = np.exp(z)
    return e / e.sum()


def softmax(z):
    """Softmax that cannot overflow: subtracting the largest score first
    changes nothing mathematically, and makes every exp() at most 1."""
    e = np.exp(z - np.max(z))
    return e / e.sum()


def log_sum_exp(z):
    """log(sum(exp(z))), computed without overflow."""
    m = np.max(z)
    return m + np.log(np.sum(np.exp(z - m)))


def char_model(text):
    """A character bigram model (Book 3, Chapter 7) of `text`: P[i, j] is
    the chance that character j follows character i, with add-one
    smoothing. Returns P and the index of each character."""
    text = text.lower()
    ix = {c: i for i, c in enumerate(sorted(set(text)))}
    C = np.ones((len(ix), len(ix)))
    for a, b in zip(text, text[1:]):
        C[ix[a], ix[b]] += 1
    return C / C.sum(axis=1, keepdims=True), ix


def char_probs(text, P, ix):
    """The chance of each next character of `text` under the model."""
    text = text.lower()
    return np.array([P[ix[a], ix[b]] for a, b in zip(text, text[1:])])


def order_times(n=50_000, seed=3, day=1_798_588_800):
    """When n orders arrived on one day, in seconds since 1 January 1970
    (`day` is midnight, 30 December 2026, UTC): busiest about 2 pm."""
    rng = np.random.default_rng(seed)
    s = np.round(rng.normal(14 * 3600, 4 * 3600, n))
    return day + np.clip(s, 0, 86_399).astype(np.int64)


def one_pass_variance(x):
    """Variance as mean(x squared) minus mean(x) squared: one pass over
    the data, but it subtracts two huge, nearly equal numbers."""
    return np.mean(x * x) - np.mean(x) ** 2


def two_pass_variance(x):
    """Variance as the mean squared distance from the mean: first find the
    mean, then measure from it. The numbers subtracted are close, so
    nothing large cancels."""
    return np.mean((x - np.mean(x)) ** 2)


def fit(X, y):
    """Least-squares coefficients (Book 1, Chapter 9)."""
    return np.linalg.lstsq(X, y, rcond=None)[0]


def spend_data(duplicate=True, noise=1e-4, seed=2):
    """Northstar customers: spend explained by spend change and basket
    size. With duplicate=True the basket size appears twice, once from
    the till and once from the app, which differ by tiny recording noise.
    Returns X (with a column of ones) and y."""
    cu = load("customers")
    rng = np.random.default_rng(seed)
    b = cu.basket_size.to_numpy()
    s = cu.spend_change.to_numpy()
    y = 2.0 * s + 1.5 * b + rng.normal(0, 0.5, len(b))
    cols = [np.ones(len(b)), s, b]
    if duplicate:
        cols.append(b + rng.normal(0, noise, len(b)))
    return np.column_stack(cols), y


def rankings(S):
    """Each row of scores ranked from best to worst (ties by page order)."""
    return np.argsort(-S, axis=1, kind="stable")


def same_answers(ref, new, tol):
    """Compare the scores `new` with the reference scores `ref` (one row
    per question). Pages may swap places only if their reference scores
    are within `tol` of each other: a near-tie. Returns a report."""
    ra, rb = rankings(ref), rankings(new)
    near = bad = 0
    for i in range(len(ref)):
        if (ra[i] == rb[i]).all():
            continue
        s = ref[i, rb[i]]                 # reference scores, new order
        up = np.diff(s) > 0               # a lower score placed higher
        if (np.diff(s)[up] <= tol).all():
            near += 1
        else:
            bad += 1
    return {"largest score change": float(np.abs(ref - new).max()),
            "same first page": int((ra[:, 0] == rb[:, 0]).sum()),
            "same full ranking": int((ra == rb).all(axis=1).sum()),
            "reordered near-ties only": near,
            "reordered beyond the tolerance": bad,
            "pass": bad == 0 and bool((ra[:, 0] == rb[:, 0]).all())}


# Chapter 2: vectorise, batch and fit in memory

def catalogue_index():
    """Book 3's TF-IDF search over the 1,413 catalogue products (name and
    description, stemmed). Returns names, texts, T, vocab and idf."""
    cat = load("catalogue")
    names = list(cat.name)
    texts = [stem(n + " " + d) for n, d in zip(cat.name, cat.description)]
    T, vocab, idf = tfidf(texts)
    return names, texts, T, vocab, idf


def customer_queries():
    """The 600 customer search queries."""
    return list(load("queries")["query"])


def top_k(S, k=10):
    """The k best products for each row of scores, best first (ties by
    product order)."""
    return np.argsort(-S, axis=-1, kind="stable")[..., :k]


def nbytes(A):
    """Memory used by a matrix's numbers, dense or sparse (CSR: the
    non-zero values, their column numbers and where each row starts)."""
    if sp.issparse(A):
        return A.data.nbytes + A.indices.nbytes + A.indptr.nbytes
    return A.nbytes


def per_number_ns(seconds, n):
    """Time per number in nanoseconds, for printing."""
    return f"{seconds / n * 1e9:.3g} ns"


def duplicates_by_pairs(names):
    """Compare every pair of names: n(n-1)/2 comparisons. Returns the
    number of comparisons and of repeated names."""
    comparisons = repeats = 0
    for i in range(len(names)):
        a = names[i]
        for j in range(i + 1, len(names)):
            comparisons += 1
            repeats += a == names[j]
    return comparisons, repeats


def duplicates_by_set(names):
    """Remember every name seen so far in a set, whose lookups take about
    the same time however big it grows: n lookups. Returns the number of
    lookups and of names already seen."""
    seen = set()
    lookups = repeats = 0
    for a in names:
        lookups += 1
        repeats += a in seen
        seen.add(a)
    return lookups, repeats


# Chapter 3: optimisers against the clock

CHURN_COLUMNS = ["spend_change", "visit_change", "basket_size",
                 "promo_share", "tenure_years", "app_user"]


def churn_data(n_train=2000):
    """Book 3's churn question: did the customer leave? The first 2,000
    customers train, the last 1,000 are held back. Columns are standardised
    with the training customers' means and spreads."""
    cu = load("customers")
    X = cu[CHURN_COLUMNS].to_numpy(float)
    y = cu.left.to_numpy(float)
    mu, sd = X[:n_train].mean(axis=0), X[:n_train].std(axis=0)
    X = (X - mu) / sd
    return X[:n_train], y[:n_train], X[n_train:], y[n_train:]


def new_net(seed=0, hidden=32, inputs=6):
    """A network with one hidden layer of tanh units (Book 3, Chapter 2),
    weights scaled by 1/sqrt(inputs) (Book 3, Chapter 4)."""
    rng = np.random.default_rng(seed)
    return [rng.normal(0, 1 / np.sqrt(inputs), (inputs, hidden)),
            np.zeros(hidden),
            rng.normal(0, 1 / np.sqrt(hidden), (hidden, 1)),
            np.zeros(1)]


def net_scores(p, X):
    """Hidden layer and output score (the log-odds of leaving)."""
    H = np.tanh(X @ p[0] + p[1])
    return H, (H @ p[2] + p[3])[:, 0]


def net_loss(p, X, y):
    """Mean cross-entropy (Book 3, Chapter 7), computed stably (Chapter 1):
    log(1 + e^z) - y z."""
    _, z = net_scores(p, X)
    return float(np.mean(np.logaddexp(0, z) - y * z))


def net_grad(p, X, y):
    """The gradient of net_loss by backpropagation (Book 3, Chapter 3)."""
    H, z = net_scores(p, X)
    d = (1 / (1 + np.exp(-z)) - y) / len(y)
    dH = (d[:, None] @ p[2].T) * (1 - H * H)
    return [X.T @ dH, dH.sum(axis=0), H.T @ d[:, None],
            d.sum(keepdims=True)]


def sgd_update(p, g, lr):
    """Plain gradient descent: step downhill, in proportion to the slope."""
    return [w - lr * gw for w, gw in zip(p, g)]


def momentum_update(p, g, m, lr, beta=0.9):
    """Momentum: keep a running sum of past gradients, m = beta m + g, and
    step along it, so steps that agree add up and zigzags cancel."""
    m = [beta * mw + gw for mw, gw in zip(m, g)]
    return [w - lr * mw for w, mw in zip(p, m)], m


def adam_update(p, g, m, v, t, lr, b1=0.9, b2=0.999, eps=1e-8):
    """Adam: a running mean of the gradient (m) and of its square (v),
    corrected for starting at zero; each weight steps by m / sqrt(v), so
    every weight moves at about the same rate whatever its slope's size."""
    m = [b1 * mw + (1 - b1) * gw for mw, gw in zip(m, g)]
    v = [b2 * vw + (1 - b2) * gw * gw for vw, gw in zip(v, g)]
    new = [w - lr * (mw / (1 - b1 ** t))
           / (np.sqrt(vw / (1 - b2 ** t)) + eps)
           for w, mw, vw in zip(p, m, v)]
    return new, m, v


def inverse_time(t, half=500):
    """A schedule: the learning rate's multiplier 1 / (1 + t / half), which
    halves the rate by step `half` and keeps shrinking it."""
    return 1 / (1 + t / half)


def train(data, opt="sgd", lr=0.1, batch=None, target=0.44, max_steps=20000,
          seed=0, schedule=None, every=10, hidden=32, beta=0.9):
    """Train a new network until its held-out loss reaches `target`
    (checked every `every` steps) or max_steps pass. batch=None uses every
    training customer each step; otherwise a random batch of that size.
    Returns steps to target (None if never), examples used, the best
    held-out loss seen, and whether training blew up."""
    Xt, yt, Xv, yv = data
    p = new_net(seed, hidden)
    rng = np.random.default_rng(seed + 100)
    m = [np.zeros_like(w) for w in p]
    v = [np.zeros_like(w) for w in p]
    examples, best = 0, np.inf
    for t in range(1, max_steps + 1):
        if batch:
            i = rng.integers(0, len(yt), batch)
            g = net_grad(p, Xt[i], yt[i])
        else:
            g = net_grad(p, Xt, yt)
        examples += batch or len(yt)
        a = lr * (schedule(t) if schedule else 1)
        if opt == "sgd":
            p = sgd_update(p, g, a)
        elif opt == "momentum":
            p, m = momentum_update(p, g, m, a, beta)
        else:
            p, m, v = adam_update(p, g, m, v, t, a)
        if t % every == 0:
            with np.errstate(over="ignore", invalid="ignore"):
                h = net_loss(p, Xv, yv)
            if not np.isfinite(h):
                return {"steps": None, "examples": examples, "best": best,
                        "blew up": True}
            best = min(best, h)
            if h <= target:
                return {"steps": t, "examples": examples, "best": best,
                        "blew up": False}
    return {"steps": None, "examples": examples, "best": best,
            "blew up": False}


def steps_text(r):
    """'80 steps', 'never (best 0.444)' or 'never (blew up)'."""
    if r["steps"] is not None:
        return f"{r['steps']:,} steps"
    if r["blew up"]:
        return "never (blew up)"
    return f"never (best {r['best']:.3f})"


# Chapter 4: smaller and approximate, with quality gates

def relevant_products():
    """For each of the 600 queries, the products a person judged relevant
    (Book 3, Chapter 8), as row numbers of the catalogue index."""
    q = load("queries")
    return [{int(x) - 1 for x in str(r).split()} for r in q.relevant]


def relevance(top, rel):
    """Mean share of each query's relevant products found in its top 10
    (out of 10, or of all of them if there are fewer than 10)."""
    return float(np.mean([len(set(t) & r) / min(len(t), len(r))
                          for t, r in zip(top, rel)]))


def agreement(top, ref):
    """Mean share of the reference top 10 that a cheaper search also
    returns: 1.0 means the same ten products for every query."""
    return float(np.mean([len(set(a) & set(b)) / len(b)
                          for a, b in zip(top, ref)]))


def search_gate(top, ref, rel, drop=0.005, agree=0.95):
    """The quality gate for a cheaper search: relevance may fall by at
    most `drop` below the exact search's, and at least `agree` of the
    exact top 10 must be returned on average."""
    r, r0, a = relevance(top, rel), relevance(ref, rel), agreement(top, ref)
    return {"relevance": r, "agreement": a,
            "pass": r >= r0 - drop and a >= agree}


def quantise_rows(E, bits):
    """Store each row as whole numbers from -L to L, L = 2^(bits-1) - 1,
    times one scale per row: the row's largest size divided by L. Returns
    the whole numbers (int8) and the scales (float32)."""
    L = 2 ** (bits - 1) - 1
    scale = np.abs(E).max(axis=1, keepdims=True) / L
    scale[scale == 0] = 1.0
    q = np.round(E / scale).astype(np.int8)
    return q, scale.astype(np.float32)


def dequantise(q, scale):
    """Back to ordinary numbers: whole numbers times their row's scale."""
    return q.astype(np.float32) * scale


def pack_codes(q, bits):
    """Really store whole numbers from quantise_rows in `bits` bits each:
    shift them to 0..2L, then pack their bits tightly into bytes (uint8),
    one packed row per product."""
    L = 2 ** (bits - 1) - 1
    u = (q.astype(np.int16) + L).astype(np.uint8)
    planes = (u[..., None] >> np.arange(bits, dtype=np.uint8)) & 1
    return np.packbits(planes.reshape(len(q), -1), axis=1)


def unpack_codes(packed, bits, d):
    """The whole numbers back from pack_codes (d numbers per row)."""
    L = 2 ** (bits - 1) - 1
    planes = np.unpackbits(packed, axis=1)[:, :d * bits]
    planes = planes.reshape(len(packed), d, bits)
    u = (planes << np.arange(bits, dtype=np.uint8)).sum(axis=2)
    return (u.astype(np.int16) - L).astype(np.int8)


def kmeans_cosine(E, k, seed=0, iters=25):
    """Group unit-length rows into k clusters by cosine similarity
    (k-means, Book 1): start from k random rows, then repeat: put each row
    with its most similar centre, and move each centre to the normalised
    mean of its rows. Returns the centres and each row's cluster."""
    rng = np.random.default_rng(seed)
    C = E[rng.choice(len(E), k, replace=False)].copy()
    for _ in range(iters):
        a = np.argmax(E @ C.T, axis=1)
        for j in range(k):
            if (a == j).any():
                c = E[a == j].mean(axis=0)
                C[j] = c / np.linalg.norm(c)
    return C, np.argmax(E @ C.T, axis=1)


def cluster_search(Q, E, C, a, probe, k=10):
    """Approximate search: score only the products in each query's
    `probe` most similar clusters. Returns the top k for each query and
    the number of products scored in all."""
    out, scored = [], 0
    for q in Q:
        near = np.argsort(-(C @ q), kind="stable")[:probe]
        idx = np.nonzero(np.isin(a, near))[0]
        scored += len(idx)
        s = np.full(len(E), -np.inf)
        s[idx] = E[idx] @ q
        out.append(top_k(s, k))
    return np.array(out), scored


def rerank(Q, E, shortlist, k=10):
    """Re-score each query's shortlist with the exact vectors E, and keep
    the best k."""
    out = []
    for q, idx in zip(Q, shortlist):
        s = np.full(len(E), -np.inf)
        s[idx] = E[idx] @ q
        out.append(top_k(s, k))
    return np.array(out)


# Chapter 5: the memory of attention

HEADS = 4                                 # the tiny model's attention heads


def name_data():
    """Book 3, Chapter 12's product names, lower case: even product ids
    train, odd ids test. Returns the alphabet ('.' marks a name's start
    and end), the training names and the test names."""
    c = load("catalogue")
    names = c["name"].str.lower().to_numpy()
    train = list(names[c["product_id"] % 2 == 0])
    test = list(names[c["product_id"] % 2 == 1])
    return ["."] + sorted({ch for n in train for ch in n}), train, test


def load_tiny_gpt(name="ch12-tiny-gpt.npz"):
    """Book 3's trained tiny language model, as plain arrays: character
    and position vectors, two blocks (norm, attention, norm, network),
    a final norm and the output matrix."""
    f = DATA / name
    if not f.exists():
        import urllib.request
        f = Path(urllib.request.urlretrieve(URL + name)[0])
    z = np.load(f)
    a = [z[f"p{i}"] for i in range(29)]
    W = {"chars": a[0], "pos": a[1], "blocks": []}
    for i in (2, 14):
        W["blocks"].append({"ln1": a[i:i + 2], "attn": a[i + 2:i + 6],
                            "ln2": a[i + 6:i + 8], "mlp": a[i + 8:i + 12]})
    W["ln"], W["out"] = a[26:28], a[28]
    return W


def random_gpt(d=64, layers=2, length=1024, vocab=33, seed=0):
    """An untrained model of the same design but any size, for timing."""
    rng = np.random.default_rng(seed)
    w = lambda i, o: rng.normal(0, i ** -0.5, (i, o))
    ones, zeros = np.ones(d), np.zeros(d)
    return {"chars": rng.normal(0, 0.1, (vocab, d)),
            "pos": rng.normal(0, 0.1, (length, d)),
            "blocks": [{"ln1": [ones, zeros],
                        "attn": [w(d, d) for _ in range(4)],
                        "ln2": [ones, zeros],
                        "mlp": [w(d, 4 * d), np.zeros(4 * d),
                                w(4 * d, d), zeros]}
                       for _ in range(layers)],
            "ln": [ones, zeros], "out": w(d, vocab)}


def layer_norm(x, gain, bias, eps=1e-5):
    """Book 3, Chapter 11: each vector to mean 0 and spread 1, then
    scaled and shifted."""
    c = x - x.mean(axis=-1, keepdims=True)
    return c / np.sqrt((c * c).mean(axis=-1, keepdims=True) + eps) * gain \
        + bias


def mlp(x, W1, b1, W2, b2):
    """The block's small network: d -> 4d -> d with a ReLU."""
    return np.maximum(x @ W1 + b1, 0) @ W2 + b2


def gpt_forward(W, ids):
    """Scores for the next token at every position of one sequence, all
    at once: causal attention over the whole sequence (Book 3)."""
    L = len(ids)
    H = W["chars"][ids] + W["pos"][:L]
    mask = np.triu(np.full((L, L), -np.inf), k=1)
    for B in W["blocks"]:
        x = layer_norm(H, *B["ln1"])
        Wq, Wk, Wv, Wo = B["attn"]
        Q, K, V = x @ Wq, x @ Wk, x @ Wv
        dh = Q.shape[1] // HEADS
        out = np.zeros_like(H)
        for h in range(HEADS):
            c = slice(h * dh, (h + 1) * dh)
            S = Q[:, c] @ K[:, c].T / np.sqrt(dh) + mask
            A = np.exp(S - S.max(axis=1, keepdims=True))
            out += (A / A.sum(axis=1, keepdims=True)) @ V[:, c] @ Wo[c]
        H = H + out
        H = H + mlp(layer_norm(H, *B["ln2"]), *B["mlp"])
    return layer_norm(H, *W["ln"]) @ W["out"]


def new_cache(W, batch=1, length=None):
    """An empty key-value cache: for every block, room for the keys and
    the values of `length` positions of `batch` sequences."""
    L = length or len(W["pos"])
    d = W["chars"].shape[1]
    return {"K": [np.zeros((batch, L, d)) for _ in W["blocks"]],
            "V": [np.zeros((batch, L, d)) for _ in W["blocks"]], "n": 0}


def squeeze(a, bits):
    """Round a vector to `bits` bits with one scale (Chapter 4); 16 means
    float16 (Chapter 1)."""
    if bits == 16:
        return a.astype(np.float16).astype(a.dtype)
    L = 2 ** (bits - 1) - 1
    s = np.abs(a).max(axis=-1, keepdims=True) / L
    s[s == 0] = 1.0
    return np.round(a / s) * s


def gpt_step(W, cache, tokens, window=None, bits=None):
    """Scores for the next token of each sequence in a batch, given one
    new token each (`tokens`, shape (batch,)). Only the new position is
    computed: its key and value join the cache, and its query attends to
    every cached position (or only the last `window`). bits=8 stores the
    cached keys and values in 8 bits."""
    t = cache["n"]
    H = W["chars"][tokens] + W["pos"][t]
    for B, K, V in zip(W["blocks"], cache["K"], cache["V"]):
        x = layer_norm(H, *B["ln1"])
        Wq, Wk, Wv, Wo = B["attn"]
        q, k, v = x @ Wq, x @ Wk, x @ Wv
        K[:, t], V[:, t] = (squeeze(k, bits), squeeze(v, bits)) if bits \
            else (k, v)
        a0 = 0 if window is None else max(0, t + 1 - window)
        Ks, Vs = K[:, a0:t + 1], V[:, a0:t + 1]
        dh = q.shape[1] // HEADS
        out = np.zeros_like(H)
        for h in range(HEADS):
            c = slice(h * dh, (h + 1) * dh)
            s = np.einsum("bd,btd->bt", q[:, c], Ks[:, :, c]) / np.sqrt(dh)
            A = np.exp(s - s.max(axis=1, keepdims=True))
            A /= A.sum(axis=1, keepdims=True)
            out += np.einsum("bt,btd->bd", A, Vs[:, :, c]) @ Wo[c]
        H = H + out
        H = H + mlp(layer_norm(H, *B["ln2"]), *B["mlp"])
    cache["n"] = t + 1
    return layer_norm(H, *W["ln"]) @ W["out"]


def log_probs(z):
    """Log-softmax of scores, computed stably (Chapter 1)."""
    m = z.max(axis=-1, keepdims=True)
    return z - m - np.log(np.exp(z - m).sum(axis=-1, keepdims=True))


def perplexity_of(W, names, alpha, cached=False, **step_options):
    """Perplexity over every character of every name (Book 3): all at
    once with gpt_forward, or one character at a time with the cache."""
    ix = {c: i for i, c in enumerate(alpha)}
    nll = []
    for n in names:
        ids = [0] + [ix[c] for c in n]
        tg = ids[1:] + [0]
        if cached:
            cache = new_cache(W)
            z = np.array([gpt_step(W, cache, np.array([i]),
                                   **step_options)[0] for i in ids])
        else:
            z = gpt_forward(W, ids)
        nll += list(-log_probs(z)[np.arange(len(tg)), tg])
    return float(np.exp(np.mean(nll)))


def write_name(W, alpha, prefix="", cached=True, length=47):
    """Greedy writing (Book 3): always the most likely next character,
    until '.' or `length` characters. cached=False recomputes the whole
    text for every new character."""
    ix = {c: i for i, c in enumerate(alpha)}
    ids = [0] + [ix[c] for c in prefix]
    cache = new_cache(W)
    if cached:
        for i in ids[:-1]:
            gpt_step(W, cache, np.array([i]))
    while len(ids) - 1 < length:
        z = (gpt_step(W, cache, np.array([ids[-1]]))[0] if cached
             else gpt_forward(W, ids)[-1])
        nxt = int(np.argmax(z))
        if nxt == 0:
            break
        ids.append(nxt)
    return "".join(alpha[i] for i in ids[1:])


def writing_work(n, d, layers, vocab, cached):
    """Multiply-adds to write n tokens one at a time. Per position, per
    block: 12 d^2 for the four attention matrices and the small network;
    per query-key pair: 2 d (a score and a weighted value). Without the
    cache, token t recomputes all t positions (and their t outputs)."""
    total = 0
    for t in range(1, n + 1):
        if cached:
            total += layers * (12 * d * d + 2 * d * t) + d * vocab
        else:
            total += layers * (12 * d * d * t + 2 * d * t * t) \
                + d * vocab * t
    return total


def cache_bytes(layers, d, length, bytes_per_number, batch=1):
    """Memory of a key-value cache: a key and a value of d numbers for
    every block, position and sequence."""
    return 2 * layers * d * length * bytes_per_number * batch


# Chapter 6: experiments for performance

SEARCH_FACTORS = {"precision": ["float64", "float32"],
                  "layout": ["dense", "sparse"], "batch": [1, 64]}

def factorial(factors):
    """Every combination of the factors' levels (a full factorial design,
    Book 2): factors is {name: [low, high]}; returns a list of dicts."""
    runs = [{}]
    for name, levels in factors.items():
        runs = [dict(r, **{name: v}) for r in runs for v in levels]
    return runs


def run_order(n_cells, replicates, seed=0):
    """Every (cell, replicate) pair in a random order, so that drift in
    the machine is spread over all the cells instead of hitting some."""
    rng = np.random.default_rng(seed)
    runs = [(c, r) for r in range(replicates) for c in range(n_cells)]
    return [runs[i] for i in rng.permutation(len(runs))]


def search_job(precision, layout, batch, T, Q):
    """A function that searches all queries Q against index T, with the
    given number format ('float64' or 'float32'), layout ('dense' or
    'sparse') and batch size (queries per matrix product)."""
    A = T.astype(precision)
    A = sp.csr_matrix(A) if layout == "sparse" else A
    Qp = Q.astype(precision)

    def job():
        for a in range(0, len(Qp), batch):
            A @ Qp[a:a + batch].T
    return job


def effects(design, y, factors):
    """Main effects and two-factor interactions (Book 2): with each
    factor's low level coded -1 and high level +1, an effect is the mean
    of y where the code (or product of codes) is +1 minus the mean where
    it is -1. Returns {name: effect}."""
    code = {f: np.array([1 if d[f] == lv[1] else -1 for d in design])
            for f, lv in factors.items()}
    y = np.asarray(y, float)
    out = {}
    names = list(factors)
    for f in names:
        out[f] = y[code[f] > 0].mean() - y[code[f] < 0].mean()
    for i, f in enumerate(names):
        for g in names[i + 1:]:
            c = code[f] * code[g]
            out[f"{f} x {g}"] = y[c > 0].mean() - y[c < 0].mean()
    return out


def paired_interval(a, b, reps=10_000, seed=0):
    """Mean of the paired differences a - b, with a bootstrap 95%
    interval (Book 2) from resampling the pairs."""
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), (reps, len(d)))].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return d.mean(), lo, hi


def digest(path):
    """The first 12 hex digits of a file's SHA-256 fingerprint: any change
    to the file changes it."""
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]


# Chapter 7: an accuracy floor and a budget

CUSTOMERS = 1_000                         # typing at the same moment
BUDGET = 16_000_000                       # bytes: weights + every cache
SLACK = 1.01                              # perplexity at most 1% higher
SAME = 0.95                               # completions unchanged, at least


def weight_count(W):
    """How many learned numbers the model has."""
    parts = [W["chars"], W["pos"], W["out"], *W["ln"]]
    parts += [a for B in W["blocks"] for p in B.values() for a in p]
    return sum(a.size for a in parts)


def stored_weights(W, bits):
    """A copy of the model as it would be stored in `bits` bits: 64 is
    unchanged, 32 and 16 are float32 and float16, and 8 or fewer round
    each matrix with one scale per output column (Chapter 4). Vectors
    (norms and biases) stay as they are."""
    def store(a):
        if bits == 64:
            return a
        if bits in (32, 16):
            return a.astype(f"float{bits}").astype(np.float64)
        if a.ndim < 2:
            return a
        return dequantise(*quantise_rows(a.T, bits)).T.astype(np.float64)
    return {"chars": store(W["chars"]), "pos": store(W["pos"]),
            "out": store(W["out"]), "ln": W["ln"],
            "blocks": [{"ln1": B["ln1"], "ln2": B["ln2"],
                        "attn": [store(a) for a in B["attn"]],
                        "mlp": [store(a) for a in B["mlp"]]}
                       for B in W["blocks"]]}


def serving_bytes(W, weight_bits, cache_bits, window=None):
    """Memory to serve CUSTOMERS at once: the weights, plus one cache
    each. Caches stored as whole numbers (fewer than 16 bits) add a
    float32 scale for every key and every value vector."""
    layers, d = len(W["blocks"]), W["chars"].shape[1]
    length = window or len(W["pos"])
    cache = cache_bytes(layers, d, length, cache_bits / 8)
    if cache_bits < 16:
        cache += 2 * layers * length * 4
    weights = weight_count(W) * weight_bits / 8
    return int(weights + CUSTOMERS * cache)


def complete(W, alpha, prefix, length=47, **step_options):
    """Greedy completion of `prefix`, with the cache options of gpt_step
    (bits, window)."""
    ix = {c: i for i, c in enumerate(alpha)}
    ids = [0] + [ix[c] for c in prefix]
    cache = new_cache(W)
    for i in ids[:-1]:
        gpt_step(W, cache, np.array([i]), **step_options)
    while len(ids) - 1 < length:
        z = gpt_step(W, cache, np.array([ids[-1]]), **step_options)[0]
        nxt = int(np.argmax(z))
        if nxt == 0:
            break
        ids.append(nxt)
    return "".join(alpha[i] for i in ids[1:])


def test_prefixes(test, n=200, chars=6):
    """The first `chars` characters of the first n test names: what a
    customer has typed when autocomplete is asked to finish."""
    return [name[:chars] for name in test[:n]]


def judge(W, alpha, test, reference, weight_bits=64, cache_bits=64,
          window=None):
    """One variant against the floor and the budget. `reference` is the
    full model's (perplexity, completions). Returns a report."""
    Wv = stored_weights(W, weight_bits)
    opts = {"window": window}
    if cache_bits < 64:
        opts["bits"] = cache_bits
    ppl = perplexity_of(Wv, test, alpha, cached=True, **opts)
    done = [complete(Wv, alpha, p, **opts) for p in test_prefixes(test)]
    same = np.mean([a == b for a, b in zip(done, reference[1])])
    mem = serving_bytes(W, weight_bits, cache_bits, window)
    return {"perplexity": ppl, "same completions": float(same),
            "memory": mem,
            "accurate": ppl <= reference[0] * SLACK and same >= SAME,
            "affordable": mem <= BUDGET}


def show(name, r):
    """One line of a variant's report, and its verdict."""
    ok = "PASS" if r["accurate"] and r["affordable"] else (
        "fails the floor" if not r["accurate"] else "over budget")
    print(f"{name:24}{r['perplexity']:7.4f}{r['same completions']:7.0%}"
          f"{r['memory'] / 1e6:8.2f} MB  {ok}")


def record(name, r, path="ch07-variants.json"):
    """Add a variant's report to the project's record file."""
    import json
    f = Path(path)
    rows = json.loads(f.read_text()) if f.exists() else {}
    rows[name] = {k: (bool(v) if isinstance(v, (bool, np.bool_)) else v)
                  for k, v in r.items()}
    f.write_text(json.dumps(rows, indent=1))


def float16_weights(W):
    """The model's matrices actually stored as float16 arrays (vectors,
    the norms and biases, stay float64): what a server would hold."""
    f = lambda a: a.astype(np.float16) if a.ndim == 2 else a
    return {"chars": f(W["chars"]), "pos": f(W["pos"]), "out": f(W["out"]),
            "ln": W["ln"],
            "blocks": [{"ln1": B["ln1"], "ln2": B["ln2"],
                        "attn": [f(a) for a in B["attn"]],
                        "mlp": [f(a) for a in B["mlp"]]}
                       for B in W["blocks"]]}


def ring_cache(W, batch, window, dtype=np.float16):
    """A bounded key-value cache that really holds only the last `window`
    positions: arrays of shape (batch, window, d) in `dtype`, written in
    a ring (position t goes to slot t % window)."""
    d = W["chars"].shape[1]
    return {"K": [np.zeros((batch, window, d), dtype) for _ in W["blocks"]],
            "V": [np.zeros((batch, window, d), dtype) for _ in W["blocks"]],
            "n": 0, "window": window}


def ring_step(W, cache, tokens):
    """gpt_step for a ring cache: the new key and value overwrite the
    oldest slot, and the query attends to the slots written so far (at
    most `window`). Positions are in the keys already, so slot order
    doesn't matter."""
    t, w = cache["n"], cache["window"]
    H = W["chars"][tokens].astype(np.float64) + W["pos"][t]
    for B, K, V in zip(W["blocks"], cache["K"], cache["V"]):
        x = layer_norm(H, *B["ln1"])
        Wq, Wk, Wv, Wo = B["attn"]
        q, k, v = x @ Wq, x @ Wk, x @ Wv
        K[:, t % w], V[:, t % w] = k, v
        m = min(t + 1, w)
        Ks, Vs = K[:, :m].astype(np.float64), V[:, :m].astype(np.float64)
        dh = q.shape[1] // HEADS
        out = np.zeros_like(H)
        for h in range(HEADS):
            c = slice(h * dh, (h + 1) * dh)
            s = np.einsum("bd,btd->bt", q[:, c], Ks[:, :, c]) / np.sqrt(dh)
            A = np.exp(s - s.max(axis=1, keepdims=True))
            A /= A.sum(axis=1, keepdims=True)
            out += np.einsum("bt,btd->bd", A, Vs[:, :, c]) @ Wo[c]
        H = H + out
        H = H + mlp(layer_norm(H, *B["ln2"]), *B["mlp"])
    cache["n"] = t + 1
    return layer_norm(H, *W["ln"]) @ W["out"]


def held_bytes(W, cache):
    """Bytes the server really holds: every weight array and every cache
    array, by their .nbytes."""
    arrays = [W["chars"], W["pos"], W["out"], *W["ln"]]
    for B in W["blocks"]:
        arrays += [*B["ln1"], *B["ln2"], *B["attn"], *B["mlp"]]
    arrays += cache["K"] + cache["V"]
    return int(sum(a.nbytes for a in arrays))


def ring_judge(W, alpha, test, reference, window):
    """Perplexity and share of unchanged completions for a model served
    with ring_step and a ring cache of `window` positions (batch 1)."""
    ix = {c: i for i, c in enumerate(alpha)}
    nll = []
    for n in test:
        ids = [0] + [ix[c] for c in n]
        cache = ring_cache(W, 1, window)
        z = np.array([ring_step(W, cache, np.array([i]))[0] for i in ids])
        nll += list(-log_probs(z)[np.arange(len(ids)), ids[1:] + [0]])
    done = []
    for p in test_prefixes(test):
        ids, cache = [0] + [ix[c] for c in p], ring_cache(W, 1, window)
        for i in ids[:-1]:
            ring_step(W, cache, np.array([i]))
        while len(ids) - 1 < 47:
            nxt = int(np.argmax(ring_step(W, cache, np.array([ids[-1]]))))
            if nxt == 0:
                break
            ids.append(nxt)
        done.append("".join(alpha[i] for i in ids[1:]))
    same = np.mean([a == b for a, b in zip(done, reference[1])])
    return float(np.exp(np.mean(nll))), float(same)
