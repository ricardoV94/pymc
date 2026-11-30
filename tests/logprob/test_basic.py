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

import gc
import operator
import warnings

import numpy as np
import pytensor
import pytensor.tensor as pt
import pytest
import scipy.stats.distributions as sp

from numdifftools import Derivative, Jacobian
from pytensor import scan
from pytensor.compile.builders import OpFromGraph
from pytensor.graph import FunctionGraph
from pytensor.graph.basic import equal_computations
from pytensor.graph.traversal import ancestors
from pytensor.tensor.random.op import RandomVariable
from scipy import special, stats

import pymc as pm

from pymc.distributions.transforms import _default_transform, log, logodds
from pymc.logprob.abstract import MeasurableOp, _logprob
from pymc.logprob.basic import (
    conditional_logp,
    icdf,
    logccdf,
    logcdf,
    logp,
    transformed_conditional_logp,
)
from pymc.logprob.transforms import ExpTransform, LogOddsTransform, LogTransform
from pymc.logprob.utils import replace_rvs_by_values
from pymc.testing import assert_no_rvs
from tests.logprob.test_transforms import DirichletScipyDist


def test_factorized_joint_logprob_basic():
    # A simple check for when `factorized_joint_logprob` is the same as `logprob`
    a = pt.random.uniform(0.0, 1.0)
    a.name = "a"
    a_value_var = a.clone()

    a_logp = conditional_logp({a: a_value_var})
    a_logp_comb = next(iter(a_logp.values()))
    a_logp_exp = logp(a, a_value_var)

    assert equal_computations([a_logp_comb], [a_logp_exp])

    # Let's try a hierarchical model
    sigma = pt.random.invgamma(0.5, 0.5)
    Y = pt.random.normal(0.0, sigma)

    sigma_value_var = sigma.clone()
    y_value_var = Y.clone()

    total_ll = conditional_logp({Y: y_value_var, sigma: sigma_value_var})
    total_ll_combined = pt.add(*total_ll.values())

    # We need to replace the reference to `sigma` in `Y` with its value
    # variable
    ll_Y = logp(Y, y_value_var)
    (ll_Y,) = replace_rvs_by_values(
        [ll_Y],
        rvs_to_values={sigma: sigma_value_var},
    )
    total_ll_exp = ll_Y + logp(sigma, sigma_value_var)

    assert equal_computations([total_ll_combined], [total_ll_exp])

    # Now, make sure we can compute a joint log-probability for a hierarchical
    # model with some non-`RandomVariable` nodes
    c = pt.random.normal()
    c.name = "c"
    b_l = c * a + 2.0
    b = pt.random.uniform(b_l, b_l + 1.0)
    b.name = "b"

    b_value_var = b.clone()
    c_value_var = c.clone()

    b_logp = conditional_logp({a: a_value_var, b: b_value_var, c: c_value_var})
    b_logp_combined = pt.sum([pt.sum(factor) for factor in b_logp.values()])

    # There shouldn't be any `RandomVariable`s in the resulting graph
    assert_no_rvs(b_logp_combined)

    res_ancestors = list(ancestors((b_logp_combined,)))
    assert b_value_var in res_ancestors
    assert c_value_var in res_ancestors
    assert a_value_var in res_ancestors


def test_factorized_joint_logprob_multi_obs():
    a = pt.random.uniform(0.0, 1.0)
    b = pt.random.normal(0.0, 1.0)

    a_val = a.clone()
    b_val = b.clone()

    logp_res = conditional_logp({a: a_val, b: b_val})
    logp_res_combined = pt.add(*logp_res.values())
    logp_exp = logp(a, a_val) + logp(b, b_val)

    assert equal_computations([logp_res_combined], [logp_exp])

    x = pt.random.normal(0, 1)
    y = pt.random.normal(x, 1)

    x_val = x.clone()
    y_val = y.clone()

    logp_res = conditional_logp({x: x_val, y: y_val})
    exp_logp = conditional_logp({x: x_val, y: y_val})
    logp_res_comb = pt.sum([pt.sum(factor) for factor in logp_res.values()])
    exp_logp_comb = pt.sum([pt.sum(factor) for factor in exp_logp.values()])

    assert equal_computations([logp_res_comb], [exp_logp_comb])


def test_factorized_joint_logprob_diff_dims():
    M = pt.matrix("M")
    x = pt.random.normal(0, 1, size=M.shape[1], name="X")
    y = pt.random.normal(M.dot(x), 1, name="Y")

    x_vv = x.clone()
    x_vv.name = "x"
    y_vv = y.clone()
    y_vv.name = "y"

    logp = conditional_logp({x: x_vv, y: y_vv})
    logp_combined = pt.sum([pt.sum(factor) for factor in logp.values()])

    M_val = np.random.normal(size=(10, 3))
    x_val = np.random.normal(size=(3,))
    y_val = np.random.normal(size=(10,))

    point = {M: M_val, x_vv: x_val, y_vv: y_val}
    logp_val = logp_combined.eval(point)

    exp_logp_val = (
        sp.norm.logpdf(x_val, 0, 1).sum() + sp.norm.logpdf(y_val, M_val.dot(x_val), 1).sum()
    )
    assert exp_logp_val == pytest.approx(logp_val)


def test_persist_inputs():
    """Make sure we don't unnecessarily clone variables."""
    x = pt.scalar("x")
    beta_rv = pt.random.normal(0, 1, name="beta")
    Y_rv = pt.random.normal(beta_rv * x, 1, name="y")

    beta_vv = beta_rv.type()
    y_vv = Y_rv.clone()

    logp = conditional_logp({beta_rv: beta_vv, Y_rv: y_vv})
    logp_combined = pt.sum([pt.sum(factor) for factor in logp.values()])

    assert x in ancestors([logp_combined])

    # Make sure we don't clone value variables when they're graphs.
    y_vv_2 = y_vv * 2
    logp_2 = conditional_logp({beta_rv: beta_vv, Y_rv: y_vv_2})
    logp_2_combined = pt.sum([pt.sum(factor) for factor in logp_2.values()])

    assert y_vv in ancestors([logp_2_combined])
    assert y_vv_2 in ancestors([logp_2_combined])

    # Even when they are random
    y_vv = pt.random.normal(name="y_vv2")
    y_vv_2 = y_vv * 2
    logp_2 = conditional_logp({beta_rv: beta_vv, Y_rv: y_vv_2})
    logp_2_combined = pt.sum([pt.sum(factor) for factor in logp_2.values()])

    assert y_vv in ancestors([logp_2_combined])
    assert y_vv_2 in ancestors([logp_2_combined])


def test_warn_rvs_conditional_logp():
    x_rv = pt.random.normal(name="x")
    y_rv = pt.random.normal(x_rv, 1, name="y")

    y_vv = y_rv.clone()

    with pytest.warns(UserWarning, match="Random variables detected in the logp graph: {x}"):
        conditional_logp({y_rv: y_vv})

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        conditional_logp({y_rv: y_vv}, warn_rvs=False)


@pytest.mark.xfail(reason="Validation of conflicting queries is deferred")
def test_multiple_rvs_to_same_value_raises():
    x_rv1 = pt.random.normal(name="x1")
    x_rv2 = pt.random.normal(name="x2")
    x = x_rv1.type()
    x.name = "x"

    msg = "More than one logprob term was assigned to the value var x"
    with pytest.raises(ValueError, match=msg):
        conditional_logp({x_rv1: x, x_rv2: x})


def test_joint_logp_basic():
    """Make sure we can compute a log-likelihood for a hierarchical model with transforms."""

    with pm.Model() as m:
        a = pm.Uniform("a", 0.0, 1.0)
        c = pm.Normal("c")
        b_l = c * a + 2.0
        b = pm.Uniform("b", b_l, b_l + 1.0)

    a_value_var = m.rvs_to_values[a]
    assert m.rvs_to_transforms[a]

    b_value_var = m.rvs_to_values[b]
    assert m.rvs_to_transforms[b]

    c_value_var = m.rvs_to_values[c]

    (b_logp,) = transformed_conditional_logp(
        (b,),
        rvs_to_values=m.rvs_to_values,
        rvs_to_transforms=m.rvs_to_transforms,
    )

    # There shouldn't be any `RandomVariable`s in the resulting graph
    assert_no_rvs(b_logp)

    res_ancestors = list(ancestors((b_logp,)))
    assert b_value_var in res_ancestors
    assert c_value_var in res_ancestors
    assert a_value_var in res_ancestors


def test_model_unchanged_logprob_access():
    # Issue #5007
    with pm.Model() as model:
        a = pm.Normal("a")
        c = pm.Uniform("c", lower=a - 1, upper=1)

    original_inputs = set(pytensor.graph.graph_inputs([c]))
    # Extract model.logp
    model.logp()
    new_inputs = set(pytensor.graph.graph_inputs([c]))
    assert original_inputs == new_inputs


def test_unexpected_rvs():
    with pm.Model() as model:
        x = pm.Normal("x")
        y = pm.CustomDist("y", logp=lambda *args: x)

    with pytest.raises(ValueError, match="^Random variables detected in the logp graph"):
        model.logp()


def test_hierarchical_logp():
    """Make sure there are no random variables in a model's log-likelihood graph."""
    with pm.Model() as m:
        x = pm.Uniform("x", lower=0, upper=1)
        y = pm.Uniform("y", lower=0, upper=x)

    logp_ancestors = list(ancestors([m.logp()]))
    ops = {a.owner.op for a in logp_ancestors if a.owner}
    assert len(ops) > 0
    assert not any(isinstance(o, RandomVariable) for o in ops)
    assert m.rvs_to_values[x] in logp_ancestors
    assert m.rvs_to_values[y] in logp_ancestors


def test_hierarchical_obs_logp():
    obs = np.array([0.5, 0.4, 5, 2])

    with pm.Model() as model:
        x = pm.Uniform("x", 0, 1, observed=obs)
        pm.Uniform("y", x, 2, observed=obs)

    logp_ancestors = list(ancestors([model.logp()]))
    ops = {a.owner.op for a in logp_ancestors if a.owner}
    assert len(ops) > 0
    assert not any(isinstance(o, RandomVariable) for o in ops)


@pytest.mark.parametrize(
    "func, scipy_func",
    [
        (logp, "logpdf"),
        (logcdf, "logcdf"),
        (icdf, "ppf"),
    ],
)
def test_probability_direct_dispatch(func, scipy_func):
    value = pt.vector("value")
    x = pm.Normal.dist(0, 1)

    np.testing.assert_almost_equal(
        func(x, value).eval({value: [0, 1]}),
        getattr(sp.norm(0, 1), scipy_func)([0, 1]),
    )

    np.testing.assert_almost_equal(
        func(x, [0, 1]).eval(),
        getattr(sp.norm(0, 1), scipy_func)([0, 1]),
    )


@pytest.mark.parametrize(
    "func, scipy_func, test_value",
    [
        (logp, "logpdf", 5.0),
        (logcdf, "logcdf", 5.0),
        (logccdf, "logccdf", 5.0),
        (icdf, "ppf", 0.7),
    ],
)
@pytest.mark.xfail(reason="Query broadcasting to additional batch dimensions is deferred")
def test_probability_inference(func, scipy_func, test_value):
    if scipy_func == "logccdf":
        # Scipy lognorm doesn't have logccdf
        expected = np.log1p(-sp.lognorm(s=1).cdf(test_value))
    else:
        expected = getattr(sp.lognorm(s=1), scipy_func)(test_value)

    res = func(pt.exp(pm.Normal.dist()), test_value).eval()
    assert res.shape == ()
    np.testing.assert_allclose(res, expected)

    res = func(pt.exp(pm.Normal.dist(size=(2,))), test_value).eval()
    assert res.shape == (2,)
    np.testing.assert_allclose(res, expected)

    res = func(pt.exp(pm.Normal.dist(size=(2,))), np.broadcast_to(test_value, (3, 2))).eval()
    assert res.shape == (3, 2)
    np.testing.assert_allclose(res, expected)


@pytest.mark.parametrize(
    "func, func_name",
    [
        (logp, "Logprob"),
        (logcdf, "LogCDF"),
        (icdf, "Inverse CDF"),
    ],
)
def test_probability_inference_fails(func, func_name):
    with pytest.raises(
        NotImplementedError,
        match=f"{func_name} method not implemented for (Elemwise{{cos,no_inplace}}|Cos)",
    ):
        func(pt.cos(pm.Normal.dist()), 1)


@pytest.mark.parametrize(
    "func, scipy_func, test_value",
    [
        (logp, "logpdf", 5.0),
        (logcdf, "logcdf", 5.0),
        (icdf, "ppf", 0.7),
    ],
)
def test_warn_rvs_probability_derivation(func, scipy_func, test_value):
    # Fail if unexpected warning is issued
    with warnings.catch_warnings():
        warnings.simplefilter("error")

        input_rv = pm.Normal.dist(0, name="input")
        # Note: This graph could correspond to a convolution of two normals
        # In which case the inference should either return that or fail explicitly
        # For now, the lopgrob submodule treats the input as a stochastic value.
        rv = pt.exp(pm.Normal.dist(input_rv))
        with pytest.warns(
            UserWarning, match="RandomVariables {input} were found in the derived graph"
        ):
            func(rv, 0.0)

        res = func(rv, 0.0, warn_rvs=False)
        # This is the problem we are warning about, as now we can no longer identify the original rv in the graph
        # or replace it by the respective value
        assert rv not in ancestors([res])

        # Test that the prescribed solution does not raise a warning and works as expected
        input_vv = input_rv.clone()
        [new_rv] = replace_rvs_by_values(
            [rv],
            rvs_to_values={input_rv: input_vv},
            rvs_to_transforms={input_rv: LogTransform()},
        )
        input_vv_test = 1.3
        np.testing.assert_almost_equal(
            func(new_rv, test_value).eval({input_vv: input_vv_test}),
            getattr(sp.lognorm(s=1, loc=0, scale=np.exp(np.exp(input_vv_test))), scipy_func)(
                test_value
            ),
        )


def test_icdf_discrete():
    p = 0.1
    value = 0.9
    dist = pm.Geometric.dist(p=p)
    dist_icdf = icdf(dist, value)
    np.testing.assert_almost_equal(
        dist_icdf.eval(),
        sp.geom.ppf(value, p),
    )


def test_ir_rewrite_does_not_disconnect_valued_rvs():
    """Check that we don't lose the dependency across RV values do to automatic rewrites.

    See ValuedRV docstrings for more context.

    Regression test for https://github.com/pymc-devs/pymc/issues/6917
    """
    a_base = pm.Normal.dist()
    a = a_base * 5
    b = pm.Normal.dist(a * 8)

    a_value = a.type()
    b_value = b.type()
    logp_b = conditional_logp({a: a_value, b: b_value})[b_value]

    assert_no_rvs(logp_b)
    np.testing.assert_allclose(
        logp_b.eval({a_value: np.pi, b_value: np.e}),
        stats.norm.logpdf(np.e, np.pi * 8, 1),
    )


@pytest.mark.xfail(reason="Evaluating constrained placeholders inside a custom logp is deferred")
def test_ir_ops_can_be_evaluated_with_warning():
    _eval_values = [None, None]

    def my_logp(value, lam):
        nonlocal _eval_values
        _eval_values[0] = value.eval()
        _eval_values[1] = lam.eval({"lam_log__": -1.5})
        return value * lam

    with pm.Model() as m:
        lam = pm.Exponential("lam")
        pm.CustomDist("y", lam, logp=my_logp, observed=[0, 1, 2])

    with pytest.warns(
        UserWarning, match="TransformedValue should not be present in the final graph"
    ):
        with pytest.warns(UserWarning, match="ValuedVar should not be present in the final graph"):
            m.logp()

    assert _eval_values[0].sum() == 3
    assert _eval_values[1] == np.exp(-1.5)


def test_broadcasted_logp_does_not_reference_rv():
    """Size referencing another RV's shape should not leak into the logp graph.

    RVs in distribution parameters (e.g. Normal(mu=rv)) are expected — they
    represent statistical dependencies. But RVs in the size are shape artifacts
    from broadcast_shape(rv, ...) that have no role in the logp computation.
    """
    rv1 = pm.Normal.dist([0, 1, 2])
    rv2 = pm.Normal.dist(0, 1, size=rv1.shape)
    assert_no_rvs(pm.logp(rv2, 0))

    # Faithful regression case for #8301
    def logp(value, sigma):
        inner = pm.Truncated.dist(pm.Normal.dist(sigma=sigma), lower=-5.0, upper=5.0)
        outer = pm.Truncated.dist(inner, lower=0.1)
        return pm.logp(outer, value)

    with pm.Model() as m:
        pm.CustomDist("x", np.ones(3), logp=logp)

    assert_no_rvs(m.logp())


@pytest.mark.xfail(
    raises=AssertionError, reason="Conditioning on values recovered by inversion is deferred"
)
def test_branching_and_invertibility():
    # Test that logprob inference can handle indepedent multi-output chains and conditioning on inverted values
    x = pt.random.normal(scale=[2, 3], size=2)
    x1, x2 = pt.split(x, splits_size=[1, 1])
    y1 = pt.log(x1)
    y2 = pt.exp(x2)
    z = pt.random.normal(loc=x)

    y1_vv = y1.type(name="y1_vv")
    y2_vv = y2.type(name="y2_vv")
    z_vv = z.type(name="z_vv")
    logp_terms = list(conditional_logp({y1: y1_vv, y2: y2_vv, z: z_vv}).values())
    assert_no_rvs(logp_terms)
    logp_fn = pytensor.function([y1_vv, y2_vv, z_vv], logp_terms)

    y1_test = np.pi
    y2_test = np.e
    y1_exp_test = np.exp(y1_test)
    y2_log_test = np.log(y2_test)
    z_test = [0, 1]
    y1_logp, y2_logp, z_logp = logp_fn([y1_test], [y2_test], z_test)
    np.testing.assert_allclose(y1_logp, stats.norm.logpdf(y1_exp_test, scale=2) + y1_test)
    np.testing.assert_allclose(y2_logp, stats.norm.logpdf(y2_log_test, scale=3) - y2_log_test)
    np.testing.assert_allclose(z_logp, stats.norm.logpdf(z_test, loc=[y1_exp_test, y2_log_test]))


@pytest.mark.xfail(
    raises=NotImplementedError,
    reason="Inverting a valued transform to resolve another transform is deferred",
)
def test_transform_conditioning_on_inverted_value():
    base_rv = pt.random.normal()
    x = pt.exp(base_rv)
    y = base_rv + pt.random.beta(2, 3)
    x_value = x.type(name="x")
    y_value = y.type(name="y")

    terms = conditional_logp({x: x_value, y: y_value})
    x_logp, y_logp = terms[x_value], terms[y_value]
    assert_no_rvs([x_logp, y_logp])
    logp_fn = pytensor.function([x_value, y_value], [x_logp, y_logp])

    x_test, y_test = 2.0, 1.0
    base_value = np.log(x_test)
    actual_x_logp, actual_y_logp = logp_fn(x_test, y_test)
    np.testing.assert_allclose(actual_x_logp, stats.norm.logpdf(base_value) - base_value)
    np.testing.assert_allclose(actual_y_logp, stats.beta.logpdf(y_test - base_value, 2, 3))


@pytest.fixture(scope="module")
def multiout_measurable_op():
    # Create a dummy Op that just returns the two inputs
    mu1, mu2 = pt.scalars("mu1", "mu2")

    class TestOpFromGraph(MeasurableOp, OpFromGraph):
        def do_constant_folding(self, fgraph, node):
            False

    multiout_op = TestOpFromGraph([mu1, mu2], [mu1 + 0.0, mu2 + 0.0])

    @_logprob.register(TestOpFromGraph)
    def logp_multiout(op, values, mu1, mu2):
        value1, value2 = values
        return value1 + mu1, value2 + mu2

    return multiout_op


class TestTransformedConditionalLogp:
    @pytest.mark.xfail(reason="The transformed value-to-logp mapping contract is deferred")
    def test_original_values_output_dict(self):
        """
        Test that the original unconstrained value variable appears an the key of
        the logprob factor
        """

        from pymc.logprob.transform_value import TransformValuesRewrite

        p_rv = pt.random.beta(1, 1, name="p")
        p_vv = p_rv.clone()

        tr = TransformValuesRewrite({p_vv: logodds})
        logp_dict = conditional_logp({p_rv: p_vv}, extra_rewrites=tr)

        assert p_vv in logp_dict

    @pytest.mark.parametrize(
        "pt_dist, dist_params, sp_dist, size",
        [
            (pt.random.uniform, (0, 1), stats.uniform, ()),
            (
                pt.random.pareto,
                (1.5, 10.5),
                lambda b, scale: stats.pareto(b, scale=scale),
                (),
            ),
            (
                pt.random.triangular,
                (1.5, 3.0, 10.5),
                lambda lower, mode, upper: stats.triang(
                    (mode - lower) / (upper - lower), loc=lower, scale=upper - lower
                ),
                (),
            ),
            (
                pt.random.halfnormal,
                (0, 1),
                stats.halfnorm,
                (),
            ),
            pytest.param(
                pt.random.wald,
                (1.5, 10.5),
                lambda mean, scale: stats.invgauss(mean / scale, scale=scale),
                (),
                marks=pytest.mark.xfail(
                    reason="We don't use PyTensor's Wald operator",
                    raises=NotImplementedError,
                ),
            ),
            (
                pt.random.exponential,
                (1.5,),
                lambda mu: stats.expon(scale=mu),
                (),
            ),
            pytest.param(
                pt.random.lognormal,
                (-1.5, 10.5),
                lambda mu, sigma: stats.lognorm(s=sigma, loc=0, scale=np.exp(mu)),
                (),
            ),
            (
                pt.random.lognormal,
                (-1.5, 1.5),
                lambda mu, sigma: stats.lognorm(s=sigma, scale=np.exp(mu)),
                (),
            ),
            pytest.param(
                pt.random.halfcauchy,
                (1.5, 10.5),
                lambda alpha, beta: stats.halfcauchy(loc=alpha, scale=beta),
                (),
                marks=pytest.mark.xfail(
                    reason="We don't use PyTensor's HalfCauchy operator",
                    raises=NotImplementedError,
                ),
            ),
            (
                pt.random.gamma,
                (1.5, 10.5),
                lambda alpha, inv_beta: stats.gamma(alpha, scale=1.0 / inv_beta),
                (),
            ),
            (
                pt.random.invgamma,
                (1.5, 10.5),
                lambda alpha, beta: stats.invgamma(alpha, scale=beta),
                (),
            ),
            (
                pm.ChiSquared.dist,
                (1.5,),
                lambda df: stats.chi2(df),
                (),
            ),
            pytest.param(
                pt.random.weibull,
                (1.5,),
                lambda c: stats.weibull_min(c),
                (),
                marks=pytest.mark.xfail(
                    reason="We don't use PyTensor's Weibull operator",
                    raises=NotImplementedError,
                ),
            ),
            (
                pt.random.beta,
                (1.5, 1.5),
                lambda alpha, beta: stats.beta(alpha, beta),
                (),
            ),
            pytest.param(
                pt.random.vonmises,
                (1.5, 10.5),
                lambda mu, kappa: stats.vonmises(kappa, loc=mu),
                (),
                marks=pytest.mark.xfail(
                    reason="The POC branch has disabled i0e for VonMises logp", raises=NameError
                ),
            ),
            pytest.param(
                pt.random.dirichlet,
                (np.array([0.7, 0.3]),),
                lambda alpha: stats.dirichlet(alpha),
                (),
                marks=pytest.mark.xfail(
                    reason="The prototype does not infer the query result rank"
                ),
            ),
            pytest.param(
                pt.random.dirichlet,
                (np.array([[0.7, 0.3], [0.9, 0.1]]),),
                lambda alpha: DirichletScipyDist(alpha),
                None,
                marks=pytest.mark.xfail(
                    reason="The prototype does not infer the query result rank"
                ),
            ),
            pytest.param(
                pt.random.dirichlet,
                (np.array([0.3, 0.7]),),
                lambda alpha: DirichletScipyDist(alpha),
                (3, 2),
                marks=pytest.mark.xfail(
                    reason="The prototype does not infer the query result rank"
                ),
            ),
        ],
    )
    def test_default_value_transform_logprob(self, pt_dist, dist_params, sp_dist, size):
        """
        This test takes a `RandomVariable` type, plus parameters, and uses it to
        construct a variable ``a`` that's used in the graph ``b =
        pt.random.normal(a, 1.0)``.  The transformed log-probability is then
        computed for ``b``.  We then test that the log-probability of ``a`` is
        properly transformed, as well as any instances of ``a`` that are used
        elsewhere in the graph (i.e. in ``b``), by comparing the graph for the
        transformed log-probability with the SciPy-derived log-probability--using a
        numeric approximation to the Jacobian term.

        TODO: This test is rather redundant with those in tess/distributions/test_transform.py
        """

        a = pt_dist(*dist_params, size=size)
        a.name = "a"
        a_value_var = pt.tensor(dtype=a.dtype, shape=(None,) * a.ndim)
        a_value_var.name = "a_value"

        b = pt.random.normal(a, 1.0)
        b.name = "b"
        b_value_var = b.clone()
        b_value_var.name = "b_value"

        transform = _default_transform(a.owner.op, a)
        res = transformed_conditional_logp(
            [a, b], rvs_to_values={a: a_value_var, b: b_value_var}, rvs_to_transforms={a: transform}
        )
        res_combined = pt.sum([pt.sum(factor) for factor in res])

        test_val_rng = np.random.RandomState(3238)

        logp_vals_fn = pytensor.function([a_value_var, b_value_var], res_combined)

        a_forward_fn = pytensor.function(
            [a_value_var], transform.forward(a_value_var, *a.owner.inputs)
        )
        a_backward_fn = pytensor.function(
            [a_value_var], transform.backward(a_value_var, *a.owner.inputs)
        )
        log_jac_fn = pytensor.function(
            [a_value_var],
            transform.log_jac_det(a_value_var, *a.owner.inputs),
            on_unused_input="ignore",
        )

        for i in range(10):
            a_dist = sp_dist(*dist_params)
            a_val = a_dist.rvs(size=size, random_state=test_val_rng).astype(a_value_var.dtype)
            b_dist = stats.norm(a_val, 1.0)
            b_val = b_dist.rvs(random_state=test_val_rng).astype(b_value_var.dtype)

            a_trans_value = a_forward_fn(a_val)

            if a_val.ndim > 0:

                def jacobian_estimate_novec(value):
                    dim_diff = a_val.ndim - value.ndim
                    if dim_diff > 0:
                        # Make sure the dimensions match the expected input
                        # dimensions for the compiled backward transform function
                        def a_backward_fn_(x):
                            x_ = np.expand_dims(x, axis=list(range(dim_diff)))
                            return a_backward_fn(x_).squeeze()

                    else:
                        a_backward_fn_ = a_backward_fn

                    jacobian_val = Jacobian(a_backward_fn_)(value)

                    n_missing_dims = jacobian_val.shape[0] - jacobian_val.shape[1]
                    if n_missing_dims > 0:
                        missing_bases = np.eye(jacobian_val.shape[0])[..., -n_missing_dims:]
                        jacobian_val = np.concatenate([jacobian_val, missing_bases], axis=-1)

                    return np.linalg.slogdet(jacobian_val)[-1]

                jacobian_estimate = np.vectorize(jacobian_estimate_novec, signature="(n)->()")

                exp_log_jac_val = jacobian_estimate(a_trans_value)
            else:
                jacobian_val = np.atleast_2d(Derivative(a_backward_fn, step=1e-6)(a_trans_value))
                exp_log_jac_val = np.linalg.slogdet(jacobian_val)[-1]

            log_jac_val = log_jac_fn(a_trans_value)
            np.testing.assert_allclose(exp_log_jac_val, log_jac_val, rtol=1e-4, atol=1e-10)

            exp_logprob_val = a_dist.logpdf(a_val).sum()
            exp_logprob_val += exp_log_jac_val.sum()
            exp_logprob_val += b_dist.logpdf(b_val).sum()

            logprob_val = logp_vals_fn(a_trans_value, b_val)

            np.testing.assert_allclose(exp_logprob_val, logprob_val, rtol=1e-4, atol=1e-10)

    @pytest.mark.parametrize("use_jacobian", [True, False])
    def test_value_transform_logprob_nojac(self, use_jacobian):
        X_rv = pt.random.halfnormal(0, 3, name="X")
        x_vv = X_rv.clone()
        x_vv.name = "x"

        [tr_logp] = transformed_conditional_logp(
            [X_rv], rvs_to_values={X_rv: x_vv}, rvs_to_transforms={X_rv: log}, jacobian=use_jacobian
        )
        tr_logp_combined = tr_logp.sum()

        np.testing.assert_allclose(
            tr_logp_combined.eval({x_vv: np.log(2.5)}),
            stats.halfnorm(0, 3).logpdf(2.5) + (np.log(2.5) if use_jacobian else 0.0),
        )

    def test_hierarchical_value_transform(self):
        """
        This model requires rv-value replacements in the backward transformation of
        the value var `x`
        """

        lower_rv = pt.random.uniform(0, 1, name="lower")
        upper_rv = pt.random.uniform(9, 10, name="upper")
        x_rv = pt.random.uniform(lower_rv, upper_rv, name="x")

        lower = lower_rv.clone()
        upper = upper_rv.clone()
        x = x_rv.clone()

        logps = transformed_conditional_logp(
            [lower_rv, upper_rv, x_rv],
            rvs_to_values={lower_rv: lower, upper_rv: upper, x_rv: x},
            rvs_to_transforms={
                rv: _default_transform(rv.owner.op, rv) for rv in (lower_rv, upper_rv, x_rv)
            },
        )
        logp_combined = pt.sum([factor.sum() for factor in logps])

        assert_no_rvs(logp_combined)
        assert not np.isinf(logp_combined.eval({lower: -10, upper: 20, x: -20}))

    def test_nondefault_value_transform(self):
        loc_rv = pt.random.uniform(-10, 10, name="loc")
        scale_rv = pt.random.uniform(-1, 1, name="scale")
        x_rv = pt.random.normal(loc_rv, scale_rv, name="x")

        loc = loc_rv.clone()
        scale = scale_rv.clone()
        x = x_rv.clone()

        logps = transformed_conditional_logp(
            [loc_rv, scale_rv, x_rv],
            rvs_to_values={loc_rv: loc, scale_rv: scale, x_rv: x},
            rvs_to_transforms={loc_rv: None, scale_rv: LogOddsTransform(), x_rv: LogTransform()},
        )
        logp_combined = pt.sum([factor.sum() for factor in logps])

        # Check numerical evaluation matches with expected transforms
        loc_val = 0
        scale_val_tr = -1
        x_val_tr = -1

        scale_val = special.expit(scale_val_tr)
        x_val = np.exp(x_val_tr)

        exp_logp = 0
        exp_logp += stats.uniform(-10, 20).logpdf(loc_val)
        exp_logp += stats.uniform(-1, 2).logpdf(scale_val)
        exp_logp += np.log(scale_val) + np.log1p(-scale_val)  # logodds log_jac_det
        exp_logp += stats.norm(loc_val, scale_val).logpdf(x_val)
        exp_logp += x_val_tr  # log log_jac_det

        np.testing.assert_allclose(
            logp_combined.eval({loc: loc_val, scale: scale_val_tr, x: x_val_tr}),
            exp_logp,
        )

    def test_no_value_transform_multiout_input(self):
        r"""Make sure that `Op`\s with multiple outputs are handled correctly."""

        # This SVD value is necessarily `1`, but it's generated by an `Op` with
        # multiple outputs and no default output.
        sd = pt.linalg.svd(pt.eye(1))[1][0]
        x_rv = pt.random.normal(0, sd, name="x")
        x = x_rv.clone()

        [logp] = transformed_conditional_logp(
            [x_rv], rvs_to_values={x_rv: x}, rvs_to_transforms={x_rv: None}
        )
        logp_combined = logp.sum()

        np.testing.assert_allclose(
            logp_combined.eval({x: 1}),
            stats.norm(0, 1).logpdf(1),
        )

    @pytest.mark.parametrize("transform_x", (True, False))
    @pytest.mark.parametrize("transform_y", (True, False))
    @pytest.mark.xfail(reason="Joint queries across multiple outputs of the same Op are deferred")
    def test_value_transform_multiout_op(self, transform_x, transform_y, multiout_measurable_op):
        x, y = multiout_measurable_op(1, 2)
        x.name = "x"
        y.name = "y"
        x_vv = x.clone()
        y_vv = y.clone()

        logps = transformed_conditional_logp(
            [x, y],
            rvs_to_values={x: x_vv, y: y_vv},
            rvs_to_transforms={
                x: LogTransform() if transform_x else None,
                y: ExpTransform() if transform_y else None,
            },
        )
        logp_combined = pt.sum([factor.sum() for factor in logps])

        x_vv_test = np.random.normal()
        y_vv_test = np.abs(np.random.normal())

        expected_logp = 0
        if not transform_x:
            expected_logp += x_vv_test + 1
        else:
            expected_logp += np.exp(x_vv_test) + 1 + x_vv_test
        # y logp
        if not transform_y:
            expected_logp += y_vv_test + 2
        else:
            expected_logp += np.log(y_vv_test) + 2 - np.log(y_vv_test)

        np.testing.assert_allclose(
            logp_combined.eval({x_vv: x_vv_test, y_vv: y_vv_test}), expected_logp
        )

    def test_transformed_rv_and_value(self):
        y_rv = pt.random.halfnormal(-1, 1, name="base_rv") + 1
        y_rv.name = "y"
        y_vv = y_rv.clone()

        [logp] = transformed_conditional_logp(
            [y_rv], rvs_to_values={y_rv: y_vv}, rvs_to_transforms={y_rv: LogTransform()}
        )
        logp_combined = logp.sum()
        assert_no_rvs(logp_combined)
        logp_fn = pytensor.function([y_vv], logp_combined)

        y_test_val = -5

        np.testing.assert_allclose(
            logp_fn(y_test_val),
            stats.halfnorm(0, 1).logpdf(np.exp(y_test_val)) + y_test_val,
        )

    @pytest.mark.filterwarnings("error")
    @pytest.mark.xfail(reason="Queries for the discrete mixture index are deferred")
    def test_mixture_transform(self):
        """Make sure that non-`RandomVariable` `MeasurableOp` variables can be transformed.

        This test is specific to `MixtureRV`, which is derived from an `OpFromGraph`.
        """

        _, I_rv = pt.random.bernoulli(
            0.5, name="I", rng=pt.random.shared_rng(seed=None), return_next_rng=True
        )
        _, Y_1_rv = pt.random.beta(
            100, 1, name="Y_1", rng=pt.random.shared_rng(seed=None), return_next_rng=True
        )
        _, Y_2_rv = pt.random.beta(
            1, 100, name="Y_2", rng=pt.random.shared_rng(seed=None), return_next_rng=True
        )

        # A `MixtureRV`, which is an `OpFromGraph` subclass, will replace this
        # `pt.stack` in the graph
        Y_rv = pt.stack([Y_1_rv, Y_2_rv])[I_rv]
        Y_rv.name = "Y"

        i_vv = I_rv.clone()
        i_vv.name = "i"
        y_vv = Y_rv.clone()
        y_vv.name = "y"

        logp_no_trans = conditional_logp(
            {Y_rv: y_vv, I_rv: i_vv},
        )
        logp_no_trans_comb = pt.sum([pt.sum(factor) for factor in logp_no_trans.values()])

        logps = transformed_conditional_logp(
            [Y_rv, I_rv],
            rvs_to_values={Y_rv: y_vv, I_rv: i_vv},
            rvs_to_transforms={Y_rv: LogTransform()},
            jacobian=False,
        )
        logp_trans_combined = pt.sum([pt.sum(factor) for factor in logps])

        # The untransformed graph should be the same as the transformed graph after
        # replacing the `Y_rv` value variable with a transformed version of itself
        logp_nt_fg = FunctionGraph(outputs=[logp_no_trans_comb], clone=False)
        y_trans = pt.exp(y_vv)
        y_trans.name = "y_log"
        logp_nt_fg.replace(y_vv, y_trans)
        logp_nt = logp_nt_fg.outputs[0]

        assert equal_computations([logp_nt], [logp_trans_combined])

    @pytest.mark.xfail(reason="Scan queries with transformed inner outputs are deferred")
    def test_scan_transform(self):
        """Test that Scan valued variables can be transformed"""

        rng, init = pt.random.beta(1, 1, name="init").owner.outputs
        init_vv = init.clone()

        def scan_step(prev_innov, prev_rng):
            next_rng, next_innov = pt.random.beta(
                prev_innov * 10, (1 - prev_innov) * 10, rng=prev_rng
            ).owner.outputs
            return next_innov, next_rng

        innov, _next_rng = scan(
            fn=scan_step,
            outputs_info=[init, rng],
            n_steps=4,
            return_updates=False,
        )
        innov.name = "innov"
        innov_vv = innov.clone()

        [_, logp] = transformed_conditional_logp(
            [init, innov],
            rvs_to_values={init: init_vv, innov: innov_vv},
            rvs_to_transforms={init: LogOddsTransform(), innov: LogOddsTransform()},
        )
        logp_fn = pytensor.function([init_vv, innov_vv], logp, on_unused_input="ignore")

        # Create an unrolled scan graph as reference
        innov = []
        prev_innov = init
        for i in range(4):
            next_innov = pt.random.beta(prev_innov * 10, (1 - prev_innov) * 10, name="innov[i]")
            innov.append(next_innov)
            prev_innov = next_innov
        innov = pt.stack(innov)
        innov.name = "innov"

        [_, ref_logp] = transformed_conditional_logp(
            [init, innov],
            rvs_to_values={init: init_vv, innov: innov_vv},
            rvs_to_transforms={init: LogOddsTransform(), innov: LogOddsTransform()},
        )
        ref_logp_fn = pytensor.function([init_vv, innov_vv], ref_logp, on_unused_input="ignore")

        test_point = {
            "init": np.array(-0.5),
            "innov": np.full((4,), -0.5),
        }
        np.testing.assert_allclose(logp_fn(**test_point), ref_logp_fn(**test_point))

    def test_halfstudent_t_with_frozen_dims(self):
        """Regression test: log_jac_det had mismatched broadcastable dims vs logp when
        dims were frozen to a single-element coordinate, causing a ValueError.
        """
        from pymc.model.transform.optimization import freeze_dims_and_data

        with pm.Model(coords={"x_dim": ["only_one"]}) as model:
            pm.HalfStudentT("x", nu=7, sigma=1, dims="x_dim")

        fmodel = freeze_dims_and_data(model)
        [x_logp] = fmodel.logp(sum=False)
        assert x_logp.type.shape == (1,)

    @pytest.mark.xfail(reason="The lifecycle of a reused value transform rewrite is deferred")
    def test_weakref_leak(self):
        """Check that the rewrite does not have a growing memory footprint.

        See #6990
        """

        from pymc.logprob.transform_value import TransformValuesRewrite

        def _growth(limit=10, peak_stats={}):
            """Vendoring of objgraph.growth

            Source: https://github.com/mgedmin/objgraph/blob/94b1ca61a11109547442701800292dcfc7f59fc8/objgraph.py#L253
            """
            gc.collect()
            objects = gc.get_objects()

            stats = {}
            for o in objects:
                n = type(o).__name__
                stats[n] = stats.get(n, 0) + 1

            deltas = {}
            for name, count in stats.items():
                old_count = peak_stats.get(name, 0)
                if count > old_count:
                    deltas[name] = count - old_count
                    peak_stats[name] = count

            deltas = sorted(deltas.items(), key=operator.itemgetter(1), reverse=True)

            if limit:
                deltas = deltas[:limit]

            return [(name, stats[name], delta) for name, delta in deltas]

        rvs_to_values = {
            pt.random.beta(1, 1, name=f"p_{i}"): pt.scalar(f"p_{i}") for i in range(30)
        }
        tr = TransformValuesRewrite(dict.fromkeys(rvs_to_values.values(), logodds))

        for i in range(6):
            conditional_logp(rvs_to_values, extra_rewrites=tr)
            res = _growth()
            if i > 2:
                assert not res, "Object counts are still growing"
