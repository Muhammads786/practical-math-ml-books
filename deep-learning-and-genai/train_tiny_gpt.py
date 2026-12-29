"""Train the tiny GPT of Chapter 12 and save it as ch12-tiny-gpt.npz.
About 8 minutes on a laptop. Run it in this folder after running the
Chapter 12 notebook, which writes the core.py it imports. The book's
labs load the saved file, so you need this only to see the training
happen or to change the model.
Training names: the even product ids (Chapter 7) except every 8th, which
is held back to decide when to stop; the odd ids are never used here."""

import sys
import time

from core import (alphabet, encode_names, names_split, new_lm, save_lm,
                  train_lm)

out = sys.argv[1] if len(sys.argv) > 1 else "ch12-tiny-gpt.npz"
train, test = names_split()
alpha = alphabet(train + test)
fit = [n for i, n in enumerate(train) if i % 8]
held = [n for i, n in enumerate(train) if not i % 8]
P = new_lm(len(alpha))
t0 = time.time()
hist = train_lm(P, encode_names(fit, alpha), encode_names(held, alpha),
                steps=1500, every=50)
for t, tr, va in hist:
    print(f"step {t:5d}  training loss {tr:.4f}  held-back loss {va:.4f}")
save_lm(P, out, hist)
print(f"saved {out} after {time.time() - t0:.0f} s")
