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

import abc
import warnings

from collections.abc import Sequence
from enum import Enum, auto
from functools import singledispatch

from pytensor import config
from pytensor.graph import Apply, Op, Variable
from pytensor.graph.type import Type
from pytensor.graph.utils import MetaType
from pytensor.tensor import TensorVariable, log1mexp
from pytensor.tensor.blockwise import Blockwise
from pytensor.tensor.elemwise import Elemwise
from pytensor.tensor.random.op import RandomVariable
from pytensor.tensor.type import TensorType, discrete_dtypes, float_dtypes
from pytensor.tensor.utils import broadcast_static_dim_lengths
from pytensor.xtensor.math import log1mexp as xtensor_log1mexp
from pytensor.xtensor.type import XTensorVariable


@singledispatch
def _logprob(
    op: Op,
    values: Sequence[TensorVariable],
    *inputs: TensorVariable,
    **kwargs,
):
    """Create a graph for the log-density/mass of a ``RandomVariable``.

    This function dispatches on the type of ``op``, which should be a subclass
    of ``RandomVariable``.  If you want to implement new density/mass graphs
    for a ``RandomVariable``, register a new function on this dispatcher.

    """
    raise NotImplementedError(f"Logprob method not implemented for {op}")


def _logprob_helper(rv, *values, **kwargs):
    """Help call `_logprob` dispatcher."""
    logprob = _logprob(rv.owner.op, values, *rv.owner.inputs, **kwargs)

    name = rv.name
    if (not name) and (len(values) == 1):
        name = values[0].name
    if name:
        if isinstance(logprob, list | tuple):
            for i, term in enumerate(logprob):
                term.name = f"{name}_logprob.{i}"
        else:
            logprob.name = f"{name}_logprob"

    return logprob


@singledispatch
def _logcdf(
    op: Op,
    value: TensorVariable,
    *inputs: TensorVariable,
):
    """Create a graph for the logcdf of a ``RandomVariable``.

    This function dispatches on the type of ``op``, which should be a subclass
    of ``RandomVariable``.  If you want to implement new logcdf graphs
    for a ``RandomVariable``, register a new function on this dispatcher.
    """
    raise NotImplementedError(f"LogCDF method not implemented for {op}")


def _logcdf_helper(rv, value):
    """Help call `_logcdf` dispatcher."""
    logcdf = _logcdf(rv.owner.op, value, *rv.owner.inputs)

    if rv.name:
        logcdf.name = f"{rv.name}_logcdf"

    return logcdf


@singledispatch
def _logccdf(
    op: Op,
    value: TensorVariable,
    *inputs: TensorVariable,
):
    """Create a graph for the log complementary CDF (log survival function) of a ``RandomVariable``.

    This function dispatches on the type of ``op``, which should be a subclass
    of ``RandomVariable``.  If you want to implement new logccdf graphs
    for a ``RandomVariable``, register a new function on this dispatcher.

    The log complementary CDF is defined as log(1 - CDF(x)), also known as the
    log survival function. For distributions with a numerically stable implementation,
    this should be used instead of computing log(1 - exp(logcdf)).
    """
    raise NotImplementedError(f"LogCCDF method not implemented for {op}")


def _logccdf_helper(rv, value):
    """Helper that calls `_logccdf` dispatcher with fallback to log1mexp(logcdf).

    If a numerically stable `_logccdf` implementation is registered for the
    distribution, it will be used. Otherwise, falls back to computing
    `log(1 - exp(logcdf))` which may be numerically unstable in the tails.
    """
    try:
        logccdf = _logccdf(rv.owner.op, value, *rv.owner.inputs)
    except NotImplementedError:
        logcdf = _logcdf_helper(rv, value)
        logccdf = (
            xtensor_log1mexp(logcdf) if isinstance(logcdf, XTensorVariable) else log1mexp(logcdf)
        )

    if rv.name:
        logccdf.name = f"{rv.name}_logccdf"

    return logccdf


@singledispatch
def _icdf(
    op: Op,
    value: TensorVariable,
    *inputs: TensorVariable,
):
    """Create a graph for the inverse CDF of a `RandomVariable`.

    This function dispatches on the type of `op`, which should be a subclass
    of `RandomVariable`.
    """
    raise NotImplementedError(f"Inverse CDF method not implemented for {op}")


def _icdf_helper(rv, value):
    """Help call `_icdf` dispatcher."""
    rv_icdf = _icdf(rv.owner.op, value, *rv.owner.inputs)

    if rv.name:
        rv_icdf.name = f"{rv.name}_icdf"

    return rv_icdf


class MeasureKind(Enum):
    CONTINUOUS = auto()
    DISCRETE = auto()
    MIXED = auto()


class MeasurableOp(abc.ABC):
    """An operation whose outputs can be assigned a measure/log-probability."""

    supp_axes: tuple[int, ...] | None = None
    measure_kind: MeasureKind | None = None

    @property
    def ndim_supp(self) -> int | None:
        return None if self.supp_axes is None else len(self.supp_axes)


MeasurableOp.register(RandomVariable)


def get_measure_kind(rv: Variable | Op | None) -> MeasureKind | None:
    """Read an output's measure kind, using the declared dtype for base RandomVariables."""
    if isinstance(rv, Variable):
        op = rv.owner_op
        if (kinds := getattr(op, "output_measure_kinds", None)) is not None:
            return kinds[rv.owner.outputs.index(rv)]
    else:
        op = rv
    if (kind := getattr(op, "measure_kind", None)) is not None:
        return kind
    if not isinstance(op, RandomVariable):
        return None

    if op.dtype in float_dtypes:
        return MeasureKind.CONTINUOUS
    if op.dtype in discrete_dtypes:
        return MeasureKind.DISCRETE
    return None


def get_support_axes(rv: TensorVariable) -> tuple[int, ...] | None:
    """Return support axes in the coordinates of the measurable tensor."""
    op = rv.owner_op
    if (output_axes := getattr(op, "output_supp_axes", None)) is not None:
        return output_axes[rv.owner.outputs.index(rv)]
    if (axes := getattr(op, "supp_axes", None)) is not None:
        return axes
    if (ndim_supp := getattr(op, "ndim_supp", None)) is not None:
        return tuple(range(rv.ndim - ndim_supp, rv.ndim))
    return None


class MeasurableElemwise(MeasurableOp, Elemwise):
    """Base class for Measurable Elemwise variables."""

    valid_scalar_types: tuple[MetaType, ...] = ()

    def __init__(self, scalar_op, *args, **kwargs):
        if not isinstance(scalar_op, self.valid_scalar_types):
            raise TypeError(
                f"scalar_op {scalar_op} is not valid for class {self.__class__}. "
                f"Acceptable types are {self.valid_scalar_types}"
            )
        super().__init__(scalar_op, *args, **kwargs)

    def __str__(self):
        """Return a string representation of the object."""
        return f"Measurable{super().__str__()}"


class MeasurableBlockwise(MeasurableOp, Blockwise):
    """Base class for Measurable Blockwise variables."""


class UnknownLogprobType(Type):
    """A probability query whose result dtype and rank have yet to be determined."""

    __props__ = ("dtype", "ndim")

    def __init__(self, dtype: str | None = None, ndim: int | None = None):
        self.dtype = dtype
        self.ndim = ndim

    def is_super(self, other):
        return (
            hasattr(other, "dtype")
            and (self.dtype is None or self.dtype == other.dtype)
            and (self.ndim is None or self.ndim == getattr(other, "ndim", None))
        )

    def filter(self, data, strict=False, allow_downcast=None):
        raise TypeError("An unresolved probability query has no numerical value")


unknown_logprob_type = UnknownLogprobType()


class AbstractLogprobQuery(Op):
    """A probability query on an expression and a value."""

    __props__ = ("result_type",)
    __str__ = Op.__str__

    def __init__(self, result_type=None):
        self.result_type = result_type

    def make_node(self, expr, value):
        result_type = unknown_logprob_type if self.result_type is None else self.result_type
        return Apply(self, [expr, value], [result_type()])

    def perform(self, node, inputs, output_storage):
        raise NotImplementedError("Probability queries must be resolved before evaluation")

    def result_axes(self, ndim, supp_axes):
        """Return the expression axes retained in the query result."""
        return tuple(axis for axis in range(ndim) if axis not in supp_axes)

    def result_dtype(self, expr):
        return expr.dtype if expr.dtype in float_dtypes else config.floatX

    def infer_result_type(self, expr, value, supp_axes):
        """Infer the tensor type of the query result from the support axes."""
        expr_shape = expr.type.shape
        value_shape = value.type.shape
        n_batch = max(value.ndim - expr.ndim, 0)
        aligned_shape = (1,) * max(expr.ndim - value.ndim, 0) + value_shape[n_batch:]
        shape = value_shape[:n_batch] + tuple(
            broadcast_static_dim_lengths((expr_shape[axis], aligned_shape[axis]))
            for axis in self.result_axes(expr.ndim, supp_axes)
        )
        dtype = self.result_type.dtype if self.result_type is not None else self.result_dtype(expr)
        return TensorType(dtype, shape=shape)

    def with_inferred_result_type(self, expr, value, supp_axes):
        """Build a query with a concrete result type from the known support axes."""
        return type(self)(self.infer_result_type(expr, value, supp_axes))(expr, value)


class LogprobQuery(AbstractLogprobQuery):
    pass


class LogCDFQuery(AbstractLogprobQuery):
    pass


class LogCCDFQuery(AbstractLogprobQuery):
    pass


class ICDFQuery(AbstractLogprobQuery):
    def result_axes(self, ndim, supp_axes):
        # The quantile result retains the RV's support axes. The shared type
        # inference currently expects the probability input to have those axes too.
        return tuple(range(ndim))

    def result_dtype(self, expr):
        # Quantiles of integer-valued variables can return NaN.
        return config.floatX if expr.dtype in discrete_dtypes else expr.dtype


logprob_query = LogprobQuery()
logcdf_query = LogCDFQuery()
logccdf_query = LogCCDFQuery()
icdf_query = ICDFQuery()


class ValuedRV(Op):
    r"""Represents the association of a measurable variable and its value.

    A `ValuedVariable` node represents the pair :math:`(Y, y)`, where  `y` the value at which :math:`Y`'s density
    or probability mass function is evaluated.

    The log-probability function takes such pairs as input, which makes these nodes in a graph an intermediate form
    that serves to construct a log-probability from a model graph.


    Notes
    -----
    The introduction of these operations achieves two goals:
    1. Identify the conditioning points between multiple, potentially interdependent measurable variables,
    and introduce the respective value variables in the IR graph.
    2. Prevent automatic rewrites across conditioning points

    About point 2. In the current framework, a RV logp cannot depend on a transformation of the value variable
    of a second RV it depends on. While this is mathematically trivial, we don't have the machinery to achieve it.

    The only case we do something like this is in the ad-hoc transform_value rewrite, but there we are
    told explicitly what value variables must be transformed before being used in the density of dependent RVs.

    For example ,the following is not supported:

    ```python
    x_log = pt.random.normal()
    x = pt.exp(x_log)
    y = pt.random.normal(loc=x_log)

    x_value = pt.scalar()
    y_value = pt.scalar()
    conditional_logprob({x: x_value, y: y_value})
    ```

    Our framework doesn't know that the density of y should depend on a (log) transform of x_value.

    Importantly, we need to prevent this limitation from being introduced automatically by our IR rewrites.
    For example given the following:

    ```python
    a_base = pm.Normal.dist()
    a = a_base * 5
    b = pm.Normal.dist(a * 8)

    a_value = scalar()
    b_value = scalar()
    conditional_logp({a: a_value, b: b_value})
    ```

    We do not want `b` to be rewritten as `pm.Normal.dist(a_base * 40)`, as it would then be disconnected from the
    valued `a` associated with `pm.Normal.dist(a_base * 5). By introducing `ValuedRV` nodes the graph looks like:

    ```python
    a_base = pm.Normal.dist()
    a = valued_rv(a_base * 5, a_value)
    b = valued_rv(a * 8, b_value)
    ```

    Since, PyTensor doesn't know what to do with `ValuedRV` nodes, there is no risk of rewriting across them
    and breaking the dependency of `b` on `a`. The new nodes isolate the graphs between conditioning points.
    """

    view_map = {0: [0]}

    def make_node(self, rv, value):
        assert isinstance(rv, Variable)
        assert isinstance(value, Variable)
        return Apply(self, [rv, value], [rv.type(name=rv.name)])

    def perform(self, node, inputs, out):
        warnings.warn("ValuedVar should not be present in the final graph!")
        out[0][0] = inputs[0]

    def infer_shape(self, node, input_shapes):
        return [input_shapes[0]]


valued_rv = ValuedRV()


class PromisedValuedRV(Op):
    r"""Marks a variable as being promised a valued variable that will only be assigned by the logprob method.

    Some measurable RVs like Join/MakeVector can combine multiple, potentially interdependent, RVs into a single
    composite valued node. Only in the logp function is this value split and sent to each component,
    but we still want to achieve the same goals that ValuedRVs achieve during the IR rewrites.

    Here is an example analogous to the one described in the docstrings of ValuedRV:

    ```python
    a_base = pt.random.normal()
    a = a_base * 5
    b = pt.random.normal(a * 8)
    ab = pt.stack([a, b])
    ab_value = pt.vector(shape=(2,))

    logp(ab, ab_value)
    ```

    The density of `ab[2]` (that is `b`) depends on `ab_value[1]` and `ab_value[0] * 8`, but this is not apparent
    in the IR representation because the values of `a` and `b` are merged together, and will only be split by the logp
    function (see why next). For the time being we introduce a PromisedValue to isolate the graphs of a and b, and
    freezing the dependency of `b` on `a` (not `a_base`).

    Now why use a new Op and not just ValuedRV? Just for convenience! In the end we still want a function from
    `ab_value` to `stack([logp(a), logp(b | a)])`, and if we split the values ahead of time we wouldn't know how to
    stack them later (or even know that we were supposed to).

    One final point, while this achieves the same goal as introducing ValuedRVs, it already constitutes a form of inference
    (knowing how/when to measure Join/MakeVectors), so we have to do it as an IR rewrite. However, we have to do it
    before any other rewrites, so you'll see that the related rewrites are registered in `early_measurable_ir_rewrites_db`.

    """

    def make_node(self, rv):
        assert isinstance(rv, Variable)
        return Apply(self, [rv], [rv.type(name=rv.name)])

    def perform(self, node, inputs, out):
        raise NotImplementedError("PromisedValuedRV should not be present in the final graph!")

    def infer_shape(self, node, input_shapes):
        return [input_shapes[0]]


promised_valued_rv = PromisedValuedRV()
