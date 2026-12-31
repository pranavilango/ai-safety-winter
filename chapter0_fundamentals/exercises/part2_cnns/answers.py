# %%
import arena_lib

exercises_dir, section_dir = arena_lib.setup("0.2")

import functools
import json
from collections import namedtuple
from dataclasses import dataclass

import einops
import numpy as np
import torch as t
import torch.nn as nn
import torch.nn.functional as F
import torchinfo
from datasets import load_dataset
from IPython.display import display
from jaxtyping import Float, Int
from liveplot import LivePlot
from PIL import Image
from rich import print as rprint
from rich.table import Table
from torch import Tensor
from torch.utils.data import DataLoader, Subset
from torchvision import models
from torchvision.transforms import v2 as transforms


MAIN = __name__ == "__main__"

import part2_cnns.tests as tests
import part2_cnns.utils as utils
from fundamentals_utils import CIFAR10

# On machines with many cores the default of one
# thread per core makes small CPU tensor operations much slower
t.set_num_threads(min(4, t.get_num_threads()))

# %%
class ReLU(nn.Module):
    def forward(self, x: Tensor) -> Tensor:
        return t.maximum(x, t.tensor(0.0))


tests.test_relu(ReLU)

# %%
class Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias=True):
        """
        A simple linear (technically, affine) transformation.

        The fields should be named `weight` and `bias` for compatibility with PyTorch.
        If `bias` is False, set `self.bias` to None.
        """
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        sf = 1 / np.sqrt(in_features)

        weight = sf * (2 * t.rand(out_features, in_features) - 1)
        self.weight = nn.Parameter(weight)

        if bias:
            bias = sf * (2 * t.rand(out_features) - 1)
            self.bias = nn.Parameter(bias)
        else:
            self.bias = None

    def forward(self, x: Tensor) -> Tensor:
        """
        x: shape (*, in_features)
        Return: shape (*, out_features)
        """
        x = einops.einsum(x, self.weight, "... in_feats, out_feats in_feats -> ... out_feats")
        if self.bias is not None:
            x += self.bias
        return x

    def extra_repr(self) -> str:
        return f"in_features: {self.in_features}, out_features: {self.out_features}, bias: {self.bias is not None}"


tests.test_linear_parameters(Linear, bias=False)
tests.test_linear_parameters(Linear, bias=True)
tests.test_linear_forward(Linear, bias=False)
tests.test_linear_forward(Linear, bias=True)

# %%
class Flatten(nn.Module):
    def __init__(self, start_dim: int = 1, end_dim: int = -1) -> None:
        super().__init__()
        self.start_dim = start_dim
        self.end_dim = end_dim

    def forward(self, input: Tensor) -> Tensor:
        """
        Flatten out dimensions from start_dim to end_dim, inclusive of both.
        """
        shape = input.shape

        # Get start & end dims, handling negative indexing for end dim
        start_dim = self.start_dim
        end_dim = self.end_dim if self.end_dim >= 0 else len(shape) + self.end_dim

        # Get the shapes to the left / right of flattened dims, as well as size of flattened middle
        shape_left = shape[:start_dim]
        shape_right = shape[end_dim + 1 :]
        shape_middle = t.prod(t.tensor(shape[start_dim : end_dim + 1])).item()

        return t.reshape(input, shape_left + (shape_middle,) + shape_right)

    def extra_repr(self) -> str:
        return ", ".join([f"{key}={getattr(self, key)}" for key in ["start_dim", "end_dim"]])

# %%
class SimpleMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            Flatten(),
            Linear(784, 100),
            ReLU(),
            Linear(100, 10)
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.layers(x)


tests.test_mlp_module(SimpleMLP)
tests.test_mlp_forward(SimpleMLP)

# %%
device = t.device("mps" if t.backends.mps.is_available() else "cuda" if t.cuda.is_available() else "cpu")

MNIST_TRANSFORM = transforms.Compose(
    [
        transforms.ToImage(),
        transforms.ToDtype(t.float32, scale=True),
        transforms.Normalize([0.1307], [0.3081]),
    ]
)


@functools.cache  # we call this several times below, so the data is only loaded & transformed once
def get_mnist(trainset_size: int = 10_000, testset_size: int = 1_000) -> tuple[list, list]:
    """Returns a subset of MNIST training data, as lists of (image, label) pairs."""

    # Get the first few images of each split (downloaded from HuggingFace the first time, then cached)
    mnist_train = load_dataset("ylecun/mnist", split="train").select(range(trainset_size))
    mnist_test = load_dataset("ylecun/mnist", split="test").select(range(testset_size))

    def to_list_of_pairs(dataset) -> list:
        # Stack the images into a single (N, 1, 28, 28) uint8 tensor & apply our transform to all of
        # them at once (much faster than transforming one image at a time)
        imgs = t.from_numpy(np.stack([np.asarray(img) for img in dataset["image"]])).unsqueeze(1)
        return list(zip(MNIST_TRANSFORM(imgs), dataset["label"]))

    return to_list_of_pairs(mnist_train), to_list_of_pairs(mnist_test)

@dataclass
class SimpleMLPTrainingArgs:
    """
    Defining this class implicitly creates an __init__ method, which sets arguments as below, e.g.
    self.batch_size=64. Any of these fields can also be overridden when you create an instance, e.g.
    SimpleMLPTrainingArgs(batch_size=128).
    """

    batch_size: int = 64
    epochs: int = 3
    learning_rate: float = 1e-3

def train(args: SimpleMLPTrainingArgs) -> tuple[LivePlot, SimpleMLP]:
    """
    Trains the model, using training parameters from the `args` object.

    Returns:
        The plot of loss & accuracy (whose full history is in `plot.data`), and the model.
    """
    model = SimpleMLP().to(device)

    mnist_trainset, mnist_testset = get_mnist()
    mnist_trainloader = DataLoader(mnist_trainset, batch_size=args.batch_size, shuffle=True)
    mnist_testloader = DataLoader(mnist_testset, batch_size=args.batch_size, shuffle=False)

    optimizer = t.optim.Adam(model.parameters(), lr=args.learning_rate)

    # Loss on the left y-axis, accuracy on the right
    plot = LivePlot(
        "loss | accuracy", total=args.epochs * len(mnist_trainloader), unit="examples", unit_scale=args.batch_size
    )
    plot["accuracy"].set_ylabel("test acc")
    plot["accuracy"].set_ylim(0, 1)
    plot["accuracy"].set_marker("o")
    plot.log(accuracy=0.1)  # we start by assuming a uniform accuracy of 10%

    for epoch in range(args.epochs):
        # Training loop
        for imgs, labels in plot(mnist_trainloader, desc=f"epoch {epoch + 1}/{args.epochs}"):
            # Move data to device, perform forward pass
            imgs, labels = imgs.to(device), labels.to(device)
            logits = model(imgs)

            # Calculate loss, perform backward pass
            loss = F.cross_entropy(logits, labels)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            # Update the plot & progress bar
            plot.log(loss=loss.item())

        accuracy_list = []
        for imgs, labels in mnist_testloader:
            imgs, labels = imgs.to(device), labels.to(device)
            with t.inference_mode():
                logits = model(imgs)
            accuracy_mean = (t.argmax(logits, dim=-1) == labels).float().mean()
            accuracy_list.append(accuracy_mean.item())
        accuracy = sum(accuracy_list) / len(accuracy_list)
            

        # Add the accuracy to the plot (one point per epoch, at the end of the epoch)
        plot.log(accuracy=accuracy)

    plot.finish()
    return plot, model

args = SimpleMLPTrainingArgs()
plot, model = train(args)
# %%
class Conv2d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
    ):
        """
        Same as torch.nn.Conv2d with bias=False.

        Name your weight field `self.weight` for compatibility with the PyTorch version.

        We assume kernel is square, with height = width = `kernel_size`.
        """
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

        sf = 1 / np.sqrt(in_channels * (kernel_size ** 2))
        weights = nn.Parameter(sf * (2 * t.rand(out_channels, in_channels, kernel_size, kernel_size) - 1))
        self.weight = weights

    def forward(self, x: Tensor) -> Tensor:
        """Apply the functional conv2d, which you can import."""
        return t.nn.functional.conv2d(x, self.weight, stride=self.stride, padding=self.padding)

    def extra_repr(self) -> str:
        keys = ["in_channels", "out_channels", "kernel_size", "stride", "padding"]
        return ", ".join([f"{key}={getattr(self, key)}" for key in keys])


tests.test_conv2d_module(Conv2d)
m = Conv2d(in_channels=24, out_channels=12, kernel_size=3, stride=2, padding=1)
print(f"Manually verify that this is an informative repr: {m}")

class MaxPool2d(nn.Module):
    def __init__(self, kernel_size: int, stride: int | None = None, padding: int = 0):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding

    def forward(self, x: Tensor) -> Tensor:
        """Call the functional version of maxpool2d."""
        return F.max_pool2d(x, kernel_size=self.kernel_size, stride=self.stride, padding=self.padding)

    def extra_repr(self) -> str:
        """Add additional information to the string representation of this class."""
        return ", ".join([f"{key}={getattr(self, key)}" for key in ["kernel_size", "stride", "padding"]])
