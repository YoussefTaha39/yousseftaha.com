"""Train the digit reader that runs in the browser on yousseftaha.com.

Data:   the UCI handwritten digits set bundled with scikit-learn (1,797 images, 8x8 pixels).
Model:  a small neural network, 64 inputs, 32 hidden units (ReLU), 10 outputs (softmax).
Output: digits.json, holding the weights, the held-out score and a few held-out examples.

Run:    pip install -r model/requirements.txt && python model/train.py
"""
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import affine_transform
from sklearn.datasets import load_digits
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

SEED = 7
COPIES = 12
rng = np.random.default_rng(SEED)


def vary(img):
    """Shift, scale, slant and re-ink one image, the way a visitor's drawing will differ."""
    angle, slant = rng.normal(0, 0.12), rng.normal(0, 0.12)
    scale = rng.uniform(0.88, 1.15, 2)
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    m = turn @ np.array([[1, 0], [slant, 1]]) @ np.diag(1 / scale)
    centre = np.array([3.5, 3.5])
    offset = centre - m @ centre + rng.uniform(-0.6, 0.6, 2)
    out = affine_transform(img, m, offset=offset, order=1)
    return np.clip(out * rng.uniform(0.85, 1.35), 0, 1)


digits = load_digits()
X = digits.images / 16.0
X_train, X_test, y_train, y_test = train_test_split(
    X, digits.target, test_size=0.2, stratify=digits.target, random_state=SEED
)

# Only the training images are varied. The held-out images stay untouched.
X_more = np.concatenate([X_train] + [np.stack([vary(i) for i in X_train]) for _ in range(COPIES)])
y_more = np.tile(y_train, COPIES + 1)

net = MLPClassifier((32,), alpha=3e-3, batch_size=128, max_iter=40, random_state=SEED)
net.fit(X_more.reshape(len(X_more), -1), y_more)

flat = X_test.reshape(len(X_test), -1)
guess = net.predict(flat)
right = int((guess == y_test).sum())
print(f"Held-out accuracy: {right}/{len(y_test)} = {right / len(y_test):.1%}")
print(confusion_matrix(y_test, guess))

# Two held-out examples of each digit for the "Show an example" button, taken in order, not picked.
examples = [[int(d), (X_test[i] * 16).astype(int).ravel().tolist()]
            for k in range(2) for d in range(10) for i in [np.flatnonzero(y_test == d)[k]]]

out = {
    "right": right,
    "total": len(y_test),
    "trained_on": len(y_train),
    "layers": [
        {"w": np.round(w.T, 3).tolist(), "b": np.round(b, 3).tolist()}
        for w, b in zip(net.coefs_, net.intercepts_)
    ],
    "examples": examples,
}
path = Path(__file__).with_name("digits.json")
path.write_text(json.dumps(out, separators=(",", ":")))
print(f"{path.name}: {path.stat().st_size / 1024:.0f} KB, {sum(w.size for w in net.coefs_) + sum(b.size for b in net.intercepts_)} parameters")
