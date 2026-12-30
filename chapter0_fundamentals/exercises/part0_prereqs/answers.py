# %%
import arena_lib

exercises_dir, section_dir = arena_lib.setup("0.0")

import einops
import numpy as np
import torch as t
from torch import Tensor

import part0_prereqs.tests as tests
from part0_prereqs.utils import display_array_as_img, display_soln_array_as_img

MAIN = __name__ == "__main__"

# %%
arr = np.load(section_dir / "numbers.npy")

arr1 = einops.rearrange(arr, "b c h w -> c (b h) w")

display_array_as_img(arr1)

# %%
arr2 = einops.repeat(arr[0], "c h w -> c (2 h) w")

display_array_as_img(arr2)

# %%
arr3 = einops.repeat(arr[0:2], "b c h w -> c (b h) (2 w)")

display_array_as_img(arr3)

# %%
arr4 = einops.repeat(arr[0], "c h w -> c (h 2) w")

display_array_as_img(arr4)

# %%
arr5 = einops.repeat(arr[0], "c h w -> h (c w)")

display_array_as_img(arr5)
# %%
arr6 = einops.rearrange(arr, "(b1 b2) c h w -> c (b1 h) (b2 w)", b1=2)

display_array_as_img(arr6)
# %%
arr7 = einops.rearrange(arr[1], "c h w -> c w h")

display_array_as_img(arr7)
# %%
arr8 = einops.reduce(arr, "(b1 b2) c (h h2) (w w2) -> c (b1 h) (b2 w)", "max", h2=2, w2=2, b1=2)

display_array_as_img(arr8)
# %%
def rearrange_1() -> Tensor:
    """Return the following tensor using only t.arange and einops.rearrange:

    [[3, 4],
     [5, 6],
     [7, 8]]
    """
    return einops.rearrange(t.arange(3, 9), "(h w) -> h w", h=3)


tests.test_rearrange_1(rearrange_1)

# %%
def rearrange_2() -> Tensor:
    """Return the following tensor using only t.arange and einops.rearrange:

    [[1, 2, 3],
     [4, 5, 6]]
    """
    return einops.rearrange(t.arange(1, 7), "(h w) -> h w", h=2)


tests.test_rearrange_2(rearrange_2)

# %%
def temperatures_average(temps: Tensor) -> Tensor:
    """Return the average temperature for each week.

    temps: a 1D tensor containing temperatures for each day.
    Length will be a multiple of 7 and the first 7 days are for the first week, second 7 days for the second week, etc.

    You can do this with a single call to reduce.
    """
    assert len(temps) % 7 == 0
    return einops.reduce(temps, "(w 7) -> w", "mean")


tests.test_temperatures_average(temperatures_average)

# %%
def temperatures_differences(temps: Tensor) -> Tensor:
    """For each day, subtract the average for the week the day belongs to.

    temps: as above
    """
    assert len(temps) % 7 == 0
    return temps - einops.repeat(temperatures_average(temps), "w -> (w 7)")


tests.test_temperatures_differences(temperatures_differences)

# %%
def temperatures_normalized(temps: Tensor) -> Tensor:
    """For each day, subtract the weekly average and divide by the weekly standard deviation.

    temps: as above

    Pass t.std to reduce.
    """
    return (temps - einops.repeat(temperatures_average(temps), "w -> (w 7)")) / einops.repeat(einops.reduce(temps, "(w 7) -> w", t.std), "w -> (w 7)")


tests.test_temperatures_normalized(temperatures_normalized)

# %%
def normalize_rows(matrix: Tensor) -> Tensor:
    """Normalize each row of the given 2D matrix.

    matrix: a 2D tensor of shape (m, n).

    Returns: a tensor of the same shape where each row is divided by its l2 norm.
    """
    return matrix / matrix.norm(dim=1, keepdim=True)


tests.test_normalize_rows(normalize_rows)

# %%
def cos_sim_matrix(matrix: Tensor) -> Tensor:
    """Return the cosine similarity matrix for each pair of rows of the given matrix.

    matrix: shape (m, n)
    """
    new_mtx = normalize_rows(matrix)
    return new_mtx @ new_mtx.T


tests.test_cos_sim_matrix(cos_sim_matrix)

# %%
def sample_distribution(probs: Tensor, n: int) -> Tensor:
    """Return n random samples from probs, where probs is a normalized probability distribution.

    probs: shape (k,) where probs[i] is the probability of event i occurring.
    n: number of random samples

    Return: shape (n,) where out[i] is an integer indicating which event was sampled.

    Use t.rand and t.cumsum to do this without any explicit loops.
    """
    raise NotImplementedError()


tests.test_sample_distribution(sample_distribution)
