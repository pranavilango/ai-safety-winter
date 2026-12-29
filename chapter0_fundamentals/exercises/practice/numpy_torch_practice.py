# NumPy and PyTorch practice. Works with no internet.
#
# How to use it
#   1. Run the setup cell first.
#   2. Fill in one function at a time, then run its cell. You'll see PASS or FAIL.
#   3. No AI, no autocomplete, no loops unless the exercise says so.
#   4. Stuck for 10 minutes? Read that ONE answer in numpy_torch_solutions.py,
#      close it, and write it again from memory.
#   5. Before running anything, say the output shape out loud.

# %% Setup (run this first)
import math
import time

import numpy as np
import torch as t
import torch.nn as nn
import torch.nn.functional as F


def check(name, test):
    """Runs a test function and prints PASS or FAIL with the reason."""
    try:
        test()
    except NotImplementedError:
        print(f"TODO  {name}")
    except AssertionError as e:
        print(f"FAIL  {name}: {e}")
    except Exception as e:
        print(f"FAIL  {name}: {type(e).__name__}: {e}")
    else:
        print(f"PASS  {name}")


def same(got, want, msg="wrong values"):
    got, want = np.asarray(got), np.asarray(want)
    assert got.shape == want.shape, f"shape is {got.shape}, should be {want.shape}"
    assert np.allclose(got, want), f"{msg}\n  got:\n{got}\n  want:\n{want}"


# =====================================================================
# PART 1: NUMPY (about 90 minutes)
# =====================================================================

# %% N0. Predict the SHAPES on paper, then print them
a = np.zeros((2, 3, 4))
# a[0]                a[:, 1]             a[:, :, 2]          a[..., None]
# a.sum(axis=1)       a.sum(axis=-1)      a.sum(axis=(0, 2))
# a.sum(axis=1, keepdims=True)            a.reshape(6, -1)
# a + np.zeros(4)     a + np.zeros((3, 1))
# One of these fails. Which, and why?     a + np.zeros(3)

# np.zeros(3, 4) and [[0 0 0], [0 0 0]] and [[[0], [0], [0]][[0], [0], [0]]] and idk what a[..., None] does
# 0 and 0 and 0
# 0 and idk what a.reshape(6, -1) does
# I think a + np.zeros((3, 1)) fails

# %% N1. grid: an n x n array counting 0, 1, 2, ... row by row
def grid(n):
    return np.arange(n * n).reshape(n, n)


def _test():
    same(grid(3), [[0, 1, 2], [3, 4, 5], [6, 7, 8]])
check("N1 grid", _test)


# %% N2. checkerboard: n x n of 0s and 1s, top left is 0
# Hint: start from zeros. a[::2] means every second row.
def checkerboard(n):
    a = np.zeros((n, n)).astype(int)
    a[::2, 1::2] = 1
    a[1::2, ::2] = 1
    return a



def _test():
    same(checkerboard(4), [[0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 1, 0]])
    same(checkerboard(3), [[0, 1, 0], [1, 0, 1], [0, 1, 0]])
check("N2 checkerboard", _test)


# %% N3. no_negatives: replace negatives with 0. Must NOT change the input.
# Hint: a boolean mask, and remember that plain b = a is not a copy.
def no_negatives(a):
    b = a.copy()
    b[b < 0] = 0
    return b


def _test():
    x = np.array([[1, -2], [-3, 4]])
    same(no_negatives(x), [[1, 0], [0, 4]])
    same(x, [[1, -2], [-3, 4]], "you changed the original array")
check("N3 no_negatives", _test)


# %% N4. normalise_rows: divide each row by its own total, so every row sums to 1
# Hint: first try it without keepdims, and read the error or the wrong answer.
def normalise_rows(a):
    dim = len(a.shape)
    j = dim - 1
    return a / a.sum(axis=j, keepdims=True)


def _test():
    same(normalise_rows(np.array([[1.0, 1, 2], [3, 3, 4]])),
         [[0.25, 0.25, 0.5], [0.3, 0.3, 0.4]])
    same(normalise_rows(np.array([[1.0, 3], [2, 2]])), [[0.25, 0.75], [0.5, 0.5]],
         "right shape, wrong direction: did you divide by column?")
check("N4 normalise_rows", _test)


# %% N5. standardise: make every COLUMN have mean 0 and standard deviation 1
def standardise(a):
    mean = a.mean(axis=-2, keepdims=True)
    std = a.std(axis=-2, keepdims=True)
    return (a - mean) / std


def _test():
    x = np.random.default_rng(0).normal(5, 3, size=(50, 4))
    out = standardise(x)
    assert out.shape == (50, 4), f"shape is {out.shape}, should be (50, 4)"
    same(out.mean(axis=0), np.zeros(4), "column means should be 0")
    same(out.std(axis=0), np.ones(4), "column stds should be 1")
check("N5 standardise", _test)


# %% N6. one_hot: labels [0, 2] with k=3 -> [[1,0,0],[0,0,1]]
# Hint: indexing with two arrays at once, a[rows, cols] = 1
def one_hot(labels, k):
    n = labels.size
    a = np.zeros((n, k))
    a[np.arange(n), labels] = 1
    return a


def _test():
    same(one_hot(np.array([0, 2, 1, 2]), 3), [[1, 0, 0], [0, 0, 1], [0, 1, 0], [0, 0, 1]])
check("N6 one_hot", _test)


# %% N7. distances: points has shape (n, d). Return (n, n) of distances between every pair.
# No loops. Hint: what shapes do points[:, None, :] and points[None, :, :] have?
# This is the best broadcasting exercise here. Draw the shapes first.
def distances(points):
    v1 = points[:, None, :]
    v2 = points[None, :, :]
    return np.sqrt(((v2 - v1) * (v2 - v1)).sum(axis=2))


def _test():
    same(distances(np.array([[0.0, 0], [3, 4], [0, 4]])), [[0, 5, 4], [5, 0, 3], [4, 3, 0]])
check("N7 distances", _test)


# %% N8. softmax over the LAST axis: exp(x) / sum(exp(x))
# The second test has big numbers. Hint: subtracting the max from x doesn't change the answer.
def softmax(x):
    mtx = np.exp(x - x.max(axis=-1, keepdims=True))
    return mtx / mtx.sum(axis=-1, keepdims=True)


def _test():
    same(softmax(np.array([[0.0, 0.0], [0.0, math.log(3)]])), [[0.5, 0.5], [0.25, 0.75]])
    same(softmax(np.array([1000.0, 1000.0])), [0.5, 0.5], "overflow: exp(1000) is too big")
    assert softmax(np.zeros((2, 3, 4))).shape == (2, 3, 4), "should work for any number of axes"
check("N8 softmax", _test)


# %% N9. attention: the heart of a transformer, in one or two lines
# q has shape (n, d), k has shape (m, d), v has shape (m, e)
#   scores  = q @ k-transposed, divided by sqrt(d)      -> what shape?
#   weights = softmax(scores)
#   return weights @ v                                   -> what shape?
def attention(q, k, v):
    scores = (q @ k.T) / (q.shape[-1] ** 0.5)
    return softmax(scores) @ v


def _test():
    k = np.eye(3) * 100
    v = np.array([[1.0, 2], [3, 4], [5, 6]])
    q = np.array([[0.0, 1, 0], [1, 0, 0]])
    same(attention(q, k, v), [[3, 4], [1, 2]], "each query should pick out its matching row of v")
    same(attention(np.zeros((1, 3)), k, v), [[3, 4]], "a zero query should average the rows")
check("N9 attention", _test)


# %% N10. Your matmul against NumPy's @
# Paste shape, transpose and matmul from matrix_tools.py here, then uncomment.
# x = np.random.default_rng(0).random((150, 150))
# start = time.perf_counter(); mine = matmul(x.tolist(), x.tolist()); mid = time.perf_counter()
# theirs = x @ x; end = time.perf_counter()
# print("same answer:", np.allclose(mine, theirs))
# print(f"yours {mid - start:.3f}s, NumPy {end - mid:.6f}s")
# Write one sentence: why is it so much faster?


# =====================================================================
# PART 2: PYTORCH (about 90 minutes)
# =====================================================================

# %% T0. Predict, then run
x = t.arange(6).reshape(2, 3)
# print(x.dtype)                         int64
# print(x.sum(dim=0), x.sum(dim=1))      tensor[(3, 5, 7)] tensor[([3], [12])]
# row = x[0]; row[0] = 99; print(x)      view; change seen in x too
# print(x.mean())                        not along a certain axis (dim in this case)


# %% T1. mean_rows: the mean of each row of an INTEGER tensor
def mean_rows(x):
    return t.mean(x, dim=-1, dtype=float)


def _test():
    same(mean_rows(t.tensor([[1, 2, 3], [4, 5, 7]])), [2, 16 / 3])
check("T1 mean_rows", _test)


# %% T2. slope: use autograd to get the derivative of x**3 + 2x at a number
# Steps: make a float tensor with requires_grad=True, compute y, call y.backward(), read .grad
def slope(value):
    x = t.tensor(value, requires_grad=True)
    y = (x ** 3) + (2 * x)
    y.backward()
    return x.grad



def _test():
    assert abs(float(slope(2.0)) - 14) < 1e-5, "3 * 2**2 + 2 = 14"
    assert abs(float(slope(0.0)) - 2) < 1e-5, "at 0 it should be 2"
check("T2 slope", _test)


# %% T3. MyLinear: your own version of nn.Linear
#   - call super().__init__() first
#   - self.weight: nn.Parameter, shape (n_out, n_in), small random numbers
#   - self.bias:   nn.Parameter, shape (n_out,), zeros
#   - forward: x has shape (batch, n_in), return (batch, n_out)
# Why nn.Parameter and not a plain tensor? The second test shows you.
class MyLinear(nn.Module):
    def __init__(self, n_in, n_out):
        super().__init__()
        self.weight = nn.Parameter(t.randn(n_out, n_in) / n_in ** 0.5)
        self.bias = nn.Parameter(t.zeros(n_out,))

    def forward(self, x):
        return (x @ self.weight.t()) + self.bias


def _test():
    layer = MyLinear(3, 2)
    x = t.randn(5, 3)
    assert layer(x).shape == (5, 2), f"shape is {tuple(layer(x).shape)}, should be (5, 2)"
    assert len(list(layer.parameters())) == 2, "PyTorch should find 2 parameters: use nn.Parameter"
    same(layer(x).detach(), F.linear(x, layer.weight, layer.bias).detach())
check("T3 MyLinear", _test)


# %% T4. TinyMLP: MyLinear -> ReLU -> MyLinear
# For ReLU use t.relu(x), or write it yourself.
class TinyMLP(nn.Module):
    def __init__(self, n_in, n_hidden, n_out):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            MyLinear(n_in, n_hidden),
            nn.ReLU(),
            MyLinear(n_hidden, n_out)
        )

    def forward(self, x):
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return logits


def _test():
    model = TinyMLP(4, 8, 3)
    assert model(t.randn(10, 4)).shape == (10, 3)
    n = sum(p.numel() for p in model.parameters())
    assert n == 67, f"should have 67 numbers to learn, found {n}. Can you work out why 67?"
check("T4 TinyMLP", _test)


# %% T5. train: the loop at the centre of all of deep learning
# Make an optimizer: t.optim.SGD(model.parameters(), lr=lr)
# Then repeat `steps` times:
#   1. predict      2. loss = mean squared error      3. clear old gradients
#   4. backward     5. optimizer step                 6. save loss.item() in a list
# Return the list. A loop is allowed here.
def train(model, x, y, lr, steps):
    optimizer = t.optim.SGD(model.parameters(), lr=lr)
    losses = []
    for step in range(steps):
        pred = model(x)
        loss = ((pred - y) ** 2).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses



def _test():
    t.manual_seed(0)
    x = t.linspace(-1, 1, 50)[:, None]
    y = 3 * x - 2
    model = MyLinear(1, 1)
    losses = train(model, x, y, lr=0.1, steps=300)
    assert len(losses) == 300, "return one loss per step"
    assert losses[-1] < 0.001, f"final loss is {losses[-1]:.4f}, should be under 0.001"
    print(f"      learned y = {model.weight.item():.2f}x + {model.bias.item():.2f}")
check("T5 train", _test)

# Now break it on purpose. Remove the line that clears the gradients, run it again,
# and write down what happens and why.


# %% T6. Stretch: classify points inside and outside a circle
# Use TinyMLP(2, 32, 2), F.cross_entropy(logits, labels) and t.optim.Adam(..., lr=0.01).
# logits has shape (batch, 2). labels are integers with shape (batch,).
def train_classifier(model, x, labels, steps=500):
    optimizer = t.optim.Adam(model.parameters(), lr=0.01)
    losses = []
    for _ in range(steps):
        logits = model(x)
        loss = F.cross_entropy(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses


def _test():
    t.manual_seed(0)
    x = t.rand(1000, 2) * 2 - 1
    labels = (x.pow(2).sum(dim=1) < 0.5).long()
    model = TinyMLP(2, 32, 2)
    train_classifier(model, x[:800], labels[:800])
    accuracy = (model(x[800:]).argmax(dim=1) == labels[800:]).float().mean().item()
    print(f"      accuracy on unseen points: {accuracy:.1%}")
    assert accuracy > 0.93, "should be above 93%"
check("T6 circle", _test)

# %% Recall (no looking). Write these from memory in your notebook:
#   1. The broadcasting rule
#   2. What keepdims does, and when you need it
#   3. The five steps inside a training loop, in order
#   4. Why nn.Parameter, and why super().__init__()
