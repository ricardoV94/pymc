#   Copyright 2024 - present The PyMC Developers
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
#
#   MIT License
#
#   Copyright (c) 2021-2022 aesara-devs
#
#   Permission is hereby granted, free of charge, to any person obtaining a copy
#   of this software and associated documentation files (the "Software"), to deal
#   in the Software without restriction, including without limitation the rights
#   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
#   copies of the Software, and to permit persons to whom the Software is
#   furnished to do so, subject to the following conditions:
#
#   The above copyright notice and this permission notice shall be included in all
#   copies or substantial portions of the Software.
#
#   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
#   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
#   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
#   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
#   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
#   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
#   SOFTWARE.

import numpy as np
import pytensor
import pytensor.tensor as pt
import pytest
import scipy.stats as st

from pymc import logp
from pymc.logprob.basic import conditional_logp
from pymc.testing import assert_no_rvs

pytestmark = pytest.mark.filterwarnings("error")


@pytest.mark.parametrize(
    "size, axis",
    [
        (10, None),
        (10, 0),
        ((2, 10), 0),
        ((2, 10), 1),
        ((3, 2, 10), 0),
        ((3, 2, 10), 1),
        ((3, 2, 10), 2),
    ],
)
def test_normal_cumsum(size, axis):
    _, rv = pt.random.normal(
        0, 1, size=size, rng=pt.random.shared_rng(seed=None), return_next_rng=True
    )
    rv = rv.cumsum(axis)
    vv = rv.clone()
    logprob = logp(rv, vv)
    assert_no_rvs(logprob)

    increments = np.ones(size, dtype=vv.dtype)
    expected = st.norm(0, 1).logpdf(increments).sum(axis=axis)
    actual = logprob.eval({vv: increments.cumsum(axis)})
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-6)


def test_cumsum_logp_with_extra_batch_axes():
    _, increments = pt.random.normal(
        size=(2, 3), rng=pt.random.shared_rng(seed=None), return_next_rng=True
    )
    path = increments.cumsum(axis=1)
    value = pt.tensor(dtype=path.dtype, shape=(None, 2, 3))
    result = logp(path, value)
    assert_no_rvs(result)

    data = np.arange(24, dtype=value.dtype).reshape(4, 2, 3) / 10
    expected = st.norm.logpdf(data).sum(axis=-1)
    np.testing.assert_allclose(result.eval({value: data.cumsum(axis=-1)}), expected, rtol=1e-6)


@pytest.mark.parametrize(
    "size, axis",
    [
        (10, None),
        (10, 0),
        ((2, 10), 0),
        ((2, 10), 1),
        ((3, 2, 10), 0),
        ((3, 2, 10), 1),
        ((3, 2, 10), 2),
    ],
)
def test_bernoulli_cumsum(size, axis):
    _, rv = pt.random.bernoulli(
        0.9, size=size, rng=pt.random.shared_rng(seed=None), return_next_rng=True
    )
    rv = rv.cumsum(axis)
    vv = rv.clone()
    logprob = logp(rv, vv)
    assert_no_rvs(logprob)

    expected = st.bernoulli(0.9).logpmf(np.ones(size)).sum(axis=axis)
    actual = logprob.eval({vv: np.ones(size, int).cumsum(axis)})
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-6)


def test_destructive_cumsum_fails():
    """Test that a cumsum that mixes dimensions fails"""
    _, x_rv = pt.random.normal(
        size=(2, 2, 2), rng=pt.random.shared_rng(seed=None), return_next_rng=True
    )
    x_rv = x_rv.cumsum()
    x_vv = x_rv.clone()
    with pytest.raises(RuntimeError, match="could not be derived"):
        conditional_logp({x_rv: x_vv})


def test_deterministic_cumsum():
    """Test that deterministic cumsum is not affected"""
    _, x_rv = pt.random.normal(
        1, 1, size=5, rng=pt.random.shared_rng(seed=None), return_next_rng=True
    )
    cumsum_x_rv = pt.cumsum(x_rv)
    _, y_rv = pt.random.normal(
        cumsum_x_rv, 1, rng=pt.random.shared_rng(seed=None), return_next_rng=True
    )

    x_vv = x_rv.clone()
    y_vv = y_rv.clone()

    logp = conditional_logp({x_rv: x_vv, y_rv: y_vv})
    logp_combined = pt.sum([pt.sum(factor) for factor in logp.values()])
    assert_no_rvs(logp_combined)

    logp_fn = pytensor.function([x_vv, y_vv], logp_combined)
    assert np.isclose(
        logp_fn(np.ones(5), np.arange(5) + 1).sum(),
        st.norm(1, 1).logpdf(1) * 10,
    )
