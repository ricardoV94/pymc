#   Copyright 2025 - present The PyMC Developers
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
from collections.abc import Callable, Sequence
from itertools import chain
from typing import Any, cast

from pytensor.compile.builders import OpFromGraph
from pytensor.graph import Apply, Op, node_rewriter
from pytensor.graph.basic import Variable
from pytensor.graph.rewriting.basic import in2out
from pytensor.tensor import TensorVariable
from pytensor.tensor import expand_dims as pt_expand_dims
from pytensor.tensor.elemwise import DimShuffle
from pytensor.tensor.random.op import RNGConsumerOp
from pytensor.tensor.random.type import RandomType
from pytensor.tensor.rewriting.ofg import inline_ofg_node
from pytensor.tensor.type import TensorType
from pytensor.tensor.utils import broadcast_static_dim_lengths
from pytensor.xtensor import as_xtensor
from pytensor.xtensor.basic import TensorFromXTensor, XTensorFromTensor, xtensor_from_tensor
from pytensor.xtensor.random import shared_rng
from pytensor.xtensor.shape import Transpose
from pytensor.xtensor.type import XTensorVariable
from pytensor.xtensor.vectorization import XRV

from pymc import modelcontext
from pymc.dims.distributions.transforms import DimTransform, log_odds_transform, log_transform
from pymc.distributions.distribution import _support_point, support_point
from pymc.distributions.shape_utils import DimsWithEllipsis, convert_dims_with_ellipsis
from pymc.logprob.abstract import (
    AbstractLogprobQuery,
    MeasurableOp,
    MeasureKind,
    get_measure_kind,
    get_support_axes,
)
from pymc.logprob.rewriting import (
    final_ir_rewrites_db,
    logprob_query_rewrites_db,
    logprob_rewrites_db,
    measurable_ir_rewrites_db,
)
from pymc.logprob.utils import filter_measurable_variables
from pymc.util import UNSET


class DimSymbolicRandomVariable(MeasurableOp, RNGConsumerOp, OpFromGraph):
    """Base class for dims distributions defined by an inner xtensor graph.

    The xtensor counterpart of :class:`~pymc.distributions.distribution.SymbolicRandomVariable`,
    for dims distributions that need an Op to dispatch logp/logcdf/support_point
    on, such as CustomDist and factory distributions like Censored or Truncated.

    It operates on XTensorVariables with named dims. Like a RandomVariable, the
    Op has a single RNG input (the last input) and its outputs are the random
    variable and the final RNG state. The inner graph must pipe the RNG through
    its random operations, or pass it through unchanged if it has none.

    The Op is inlined away wherever the demarcation is not needed: at compile
    time (``is_inline``) and during logprob inference when the logp is derived
    automatically from the inner graph (``inline_logprob``).
    """

    inline_logprob = False
    rv_op: Callable | None = None
    """Constructor of the variable, with signature (*params, extra_dims, rng),
    that returns (next_rng, rv) like the pytensor XRV constructors.

    Like in SymbolicRandomVariable, it is defined on the Op subclass: as a
    classmethod, or as a staticmethod closure on dynamically created subclasses
    when it requires build-time state (as in CustomDist).
    """

    def __init__(
        self,
        *args,
        extra_dims: Sequence[str] = (),
        measure_kind: MeasureKind | None = None,
        supp_axes: tuple[int, ...] | None = None,
        **kwargs,
    ):
        # The inputs must be (*params, *extra_dim_lengths, rng)
        self.extra_dims = tuple(extra_dims)
        if measure_kind is not None:
            self.measure_kind = measure_kind
        if supp_axes is not None:
            self.supp_axes = supp_axes
        kwargs.setdefault("inline", True)
        kwargs.setdefault("on_unused_input", "ignore")
        super().__init__(*args, **kwargs)
        rng_inputs = [inp for inp in self.inner_inputs if isinstance(inp.type, RandomType)]
        if len(rng_inputs) != 1 or self.inner_inputs[-1] is not rng_inputs[0]:
            raise ValueError(f"{type(self).__name__} requires a single RNG as the last input")
        if len(self.inner_outputs) != 2 or not isinstance(self.inner_outputs[-1].type, RandomType):
            raise ValueError(f"{type(self).__name__} requires (rv, next_rng) as outputs")

    @property
    def n_params(self) -> int:
        return len(self.inner_inputs) - len(self.extra_dims) - 1

    def update(self, node) -> dict[Variable, Variable]:
        [rng_input] = [inp for inp in node.inputs if isinstance(inp.type, RandomType)]
        return {rng_input: node.outputs[1]}

    def rebuild_with_extra_dims(self, node, extra_dims: dict[str, Any]) -> XTensorVariable:
        """Recreate the variable of this node with additional extra batch dims.

        Used by `expand_dist_dims` when factory distributions need to add dims
        to their components. A fresh RNG is used, so the new and old variables
        are not correlated.
        """
        if self.rv_op is None:
            raise NotImplementedError(
                f"{type(self).__name__} does not define rv_op and cannot be rebuilt"
            )
        n_params = self.n_params
        params = node.inputs[:n_params]
        old_extra_dims = dict(
            zip(self.extra_dims, node.inputs[n_params : n_params + len(self.extra_dims)])
        )
        _next_rng, rv = self.rv_op(*params, extra_dims={**extra_dims, **old_extra_dims})
        return rv


@node_rewriter([DimSymbolicRandomVariable])
def inline_dim_symbolic_rv(fgraph, node):
    """Expand a DimSymbolicRandomVariable when obtaining the logp graph if `inline_logprob` is True."""
    if not node.op.inline_logprob:
        return None
    return inline_ofg_node(node)


# Registered before pre-canonicalization, like inline_SymbolicRandomVariable
logprob_rewrites_db.register(
    "inline_DimSymbolicRandomVariable",
    in2out(inline_dim_symbolic_rv),
    "basic",
    position=-20,
)


@_support_point.register(DimShuffle)
def dimshuffle_support_point(ds_op, _, rv):
    # We implement support point for DimShuffle because
    # DimDistribution can register a transposed version of a variable.

    return ds_op(support_point(rv))


@_support_point.register(XTensorFromTensor)
def xtensor_from_tensor_support_point(xtensor_op, _, rv):
    # We remove the xtensor_from_tensor operation, so initial_point doesn't have to do a further lowering
    return xtensor_op(support_point(rv))


class MeasurableXTensorFromTensor(MeasurableOp, XTensorFromTensor):
    __props__ = (*XTensorFromTensor.__props__, "supp_axes", "measure_kind")  # type: ignore[assignment]

    def __init__(self, dims, *, supp_axes, measure_kind):
        super().__init__(dims=dims)
        self.supp_axes = supp_axes
        self.measure_kind = measure_kind


@node_rewriter([XTensorFromTensor])
def find_measurable_xtensor_from_tensor(fgraph, node) -> list[XTensorVariable] | None:
    if isinstance(node.op, MeasurableXTensorFromTensor):
        return None

    if not filter_measurable_variables(node.inputs):
        return None

    [rv] = node.inputs
    supp_axes = get_support_axes(rv)
    if supp_axes is None:
        return None
    op = MeasurableXTensorFromTensor(
        dims=node.op.dims, supp_axes=supp_axes, measure_kind=get_measure_kind(rv)
    )
    return [cast(XTensorVariable, op(rv))]


def _to_tensor(op: MeasurableXTensorFromTensor, value: XTensorVariable) -> TensorVariable:
    # Align dims that are shared between value and op to the right
    value_dims_set = set(value.dims)
    shared_dims = [dim for dim in op.dims if dim in value_dims_set]
    value = value.transpose(..., *shared_dims)
    # Add dummy broadcastable dimensions for dimensions present in the op but missing in the value
    n_value_unique_dims = len(value_dims_set) - len(shared_dims)
    missing_axis = [
        i for i, dim in enumerate(op.dims, start=n_value_unique_dims) if dim not in value_dims_set
    ]
    return pt_expand_dims(value.values, axis=missing_axis)


@node_rewriter([AbstractLogprobQuery])
def measurable_xtensor_from_tensor_query(fgraph, node):
    expr, value = node.inputs
    match expr.owner_op_and_inputs:
        case MeasurableXTensorFromTensor() as op, rv:
            pass
        case _:
            return None

    query = node.op
    tensor_value = _to_tensor(op, value)
    extra_dims = tuple(dim for dim in value.dims if dim not in op.dims)
    offset = len(extra_dims)
    axes = query.result_axes(rv.ndim, op.supp_axes)
    result_dims = (*extra_dims, *(op.dims[axis] for axis in axes))
    result_shape = tensor_value.type.shape[:offset] + tuple(
        broadcast_static_dim_lengths((rv.type.shape[axis], tensor_value.type.shape[offset + axis]))
        for axis in axes
    )
    dtype = query.result_type.dtype if query.result_type is not None else query.result_dtype(expr)
    child = type(query)(TensorType(dtype, shape=result_shape))(rv, tensor_value)
    return [xtensor_from_tensor(child, dims=result_dims)]


measurable_ir_rewrites_db.register(
    "measurable_xtensor_from_tensor", find_measurable_xtensor_from_tensor, "basic", "xtensor"
)
logprob_query_rewrites_db.register(
    "measurable_xtensor_from_tensor_query", measurable_xtensor_from_tensor_query, "basic", "xtensor"
)


class MeasurableTensorFromXTensor(MeasurableOp, TensorFromXTensor):
    """Bridge that lets tensor-level measurable machinery see through the type boundary.

    Needed when a measurable xtensor variable (e.g. a DimSymbolicRandomVariable
    that is not inlined) is consumed by lowered tensor operations, like the clip
    of a Censored distribution.
    """

    __props__ = ("supp_axes", "measure_kind")  # type: ignore[assignment]

    def __init__(self, *, supp_axes, measure_kind):
        super().__init__()
        self.supp_axes = supp_axes
        self.measure_kind = measure_kind


@node_rewriter([TensorFromXTensor])
def find_measurable_tensor_from_xtensor(fgraph, node) -> list[TensorVariable] | None:
    if isinstance(node.op, MeasurableTensorFromXTensor):
        return None
    if not filter_measurable_variables(node.inputs):
        return None
    [rv] = node.inputs
    op = MeasurableTensorFromXTensor(
        supp_axes=get_support_axes(rv), measure_kind=get_measure_kind(rv)
    )
    return [cast(TensorVariable, op(rv))]


class TensorFromXTensorQueryResult(Op):
    """Convert a named query's result once its density layout is known."""

    __props__ = ("dims", "result_type")

    def __init__(self, dims, result_type):
        self.dims = dims
        self.result_type = result_type

    def make_node(self, term):
        return Apply(self, [term], [self.result_type()])

    def perform(self, node, inputs, output_storage):
        raise NotImplementedError("Query result conversion must be resolved before evaluation")


@node_rewriter([AbstractLogprobQuery])
def measurable_tensor_from_xtensor_query(fgraph, node):
    expr, value = node.inputs
    match expr.owner_op_and_inputs:
        case MeasurableTensorFromXTensor(), rv:
            pass
        case _:
            return None

    value_xt = xtensor_from_tensor(value, dims=rv.dims)
    child_query = type(node.op)()(rv, value_xt)
    return [TensorFromXTensorQueryResult(rv.dims, node.outputs[0].type)(child_query)]


@node_rewriter([TensorFromXTensorQueryResult])
def lower_xtensor_query_result(fgraph, node):
    [term] = node.inputs
    if isinstance(term, XTensorVariable):
        term = term.transpose(*(dim for dim in node.op.dims if dim in term.dims)).values
    elif not isinstance(term, TensorVariable):
        return None

    result_type = node.op.result_type
    if isinstance(result_type, TensorType):
        term = result_type.filter_variable(term.astype(result_type.dtype))
    return [term]


measurable_ir_rewrites_db.register(
    "measurable_tensor_from_xtensor", find_measurable_tensor_from_xtensor, "basic", "xtensor"
)
logprob_query_rewrites_db.register(
    "measurable_tensor_from_xtensor_query", measurable_tensor_from_xtensor_query, "basic", "xtensor"
)
final_ir_rewrites_db.register(
    "lower_xtensor_query_result", lower_xtensor_query_result, "basic", "xtensor"
)


def copy_docstring(regular_cls):
    # Copy docstring from regular distribution class to dims class
    def get_regular_docstring(dims_cls):
        if regular_cls and regular_cls.__doc__ and dims_cls.__doc__ is None:
            dims_cls.__doc__ = regular_cls.__doc__.replace("tensor_like", "xtensor_like")
        return dims_cls

    return get_regular_docstring


class DimDistribution:
    """Base class for PyMC distribution that wrap pytensor.xtensor.random operations, and follow xarray-like semantics."""

    xrv_op: Callable
    default_transform: DimTransform | None = None

    @staticmethod
    def _as_xtensor(x):
        try:
            return as_xtensor(x)
        except TypeError:
            raise ValueError(
                f"Variable {x} must have dims associated with it.\n"
                "To avoid subtle bugs, PyMC does not make any assumptions about the dims of parameters.\n"
                "Use `pymc.dims.as_xtensor(..., dims=...)` to specify the dims explicitly."
            )

    def __new__(
        cls,
        name: str,
        *dist_params,
        dims: DimsWithEllipsis | None = None,
        initval=None,
        observed=None,
        total_size=None,
        transform=UNSET,
        default_transform=UNSET,
        model=None,
        **kwargs,
    ):
        try:
            model = modelcontext(model)
        except TypeError:
            raise TypeError(
                "No model on context stack, which is needed to instantiate distributions. "
                "Add variable inside a 'with model:' block, or use the '.dist' syntax for a standalone distribution."
            )

        if not isinstance(name, str):
            raise TypeError(f"Name needs to be a string but got: {name}")

        dims = convert_dims_with_ellipsis(dims)
        if dims is None:
            dim_lengths = {}
        else:
            try:
                dim_lengths = {dim: model.dim_lengths[dim] for dim in dims if dim is not Ellipsis}
            except KeyError:
                raise ValueError(
                    f"Not all dims {dims} are part of the model coords. "
                    f"Add them at initialization time or use `model.add_coord` before defining the distribution."
                )

        if observed is not None:
            observed = cls._as_xtensor(observed)

            # Propagate observed dims to dim_lengths
            for observed_dim in observed.type.dims:
                if observed_dim not in dim_lengths:
                    dim_lengths[observed_dim] = model.dim_lengths[observed_dim]

        rv = cls.dist(*dist_params, dim_lengths=dim_lengths, **kwargs)

        # User provided dims must specify all dims or use ellipsis
        if dims is not None:
            if (... not in dims) and (set(dims) != set(rv.type.dims)):
                raise ValueError(
                    f"Provided dims {dims} do not match the distribution's output dims {rv.type.dims}. "
                    "Use ellipsis to specify all other dimensions."
                )
            # Use provided dims to transpose the output to the desired order
            rv = rv.transpose(*dims)

        rv_dims = rv.type.dims
        if observed is None:
            if default_transform is UNSET:
                default_transform = cls.default_transform
        else:
            # Align observed dims with those of the RV
            # TODO: If this fails give a more informative error message
            observed = observed.transpose(*rv_dims)

        # Check user didn't pass regular transforms
        if transform not in (UNSET, None):
            if not isinstance(transform, DimTransform):
                raise TypeError(
                    f"Transform must be a DimTransform, form pymc.dims.transforms, but got {type(transform)}."
                )
        if default_transform not in (UNSET, None):
            if not isinstance(default_transform, DimTransform):
                raise TypeError(
                    f"default_transform must be a DimTransform, from pymc.dims.transforms, but got {type(default_transform)}."
                )

        rv = model.register_rv(
            rv,
            name=name,
            observed=observed,
            total_size=total_size,
            dims=rv_dims,
            transform=transform,
            default_transform=default_transform,
            initval=initval,
        )

        return as_xtensor(rv, dims=rv_dims)

    @classmethod
    def dist(
        cls,
        dist_params,
        *,
        dim_lengths: dict[str, Variable | int] | None = None,
        core_dims: str | Sequence[str] | None = None,
        **kwargs,
    ) -> XTensorVariable:
        for invalid_kwarg in ("size", "shape", "dims"):
            if invalid_kwarg in kwargs:
                raise TypeError(f"DimDistribution does not accept {invalid_kwarg} argument.")

        # XRV requires only extra_dims, not dims
        dist_params = [cls._as_xtensor(param) for param in dist_params]

        if dim_lengths is None:
            extra_dims = None
        else:
            # Exclude dims that are implied by the parameters or core_dims
            implied_dims = set(chain.from_iterable(param.type.dims for param in dist_params))
            if core_dims is not None:
                if isinstance(core_dims, str):
                    implied_dims.add(core_dims)
                else:
                    implied_dims.update(core_dims)

            extra_dims = {
                dim: length for dim, length in dim_lengths.items() if dim not in implied_dims
            }
        if kwargs.get("rng") is None:
            kwargs["rng"] = shared_rng(seed=None)
        _, rv = cls.xrv_op(
            *dist_params,
            extra_dims=extra_dims,
            core_dims=core_dims,
            return_next_rng=True,
            **kwargs,
        )
        return rv


class VectorDimDistribution(DimDistribution):
    @classmethod
    def dist(self, *args, core_dims: str | Sequence[str] | None = None, **kwargs):
        # Add a helpful error message if core_dims is not provided
        if core_dims is None:
            raise ValueError(
                f"{self.__name__} requires core_dims to be specified, as it involves non-scalar inputs or outputs."
                "Check the documentation of the distribution for details."
            )
        return super().dist(*args, core_dims=core_dims, **kwargs)


class PositiveDimDistribution(DimDistribution):
    """Base class for positive continuous distributions."""

    default_transform = log_transform


class UnitDimDistribution(DimDistribution):
    """Base class for unit-valued distributions."""

    default_transform = log_odds_transform


def expand_dist_dims(dist: XTensorVariable, extra_dims: dict[str, Any]) -> XTensorVariable:
    if overlap := (set(extra_dims) & set(dist.dims)):
        raise ValueError(f"extra_dims already present in distribution: {sorted(overlap)}")

    op = None if dist.owner is None else dist.owner.op
    match op:
        case XRV():
            # Recreate dist with new extra dims
            dist_props = dist.owner.op._props_dict()
            dist_props["extra_dims"] = (*(extra_dims.keys()), *dist_props["extra_dims"])
            new_dist_op = type(dist.owner.op)(**dist_props)
            _old_rng, *params_and_dim_lengths = dist.owner.inputs
            # We don't propagate the old RNG, because we don't want the new and old dists to be correlated
            new_rng = shared_rng(seed=None)
            return new_dist_op(new_rng, *extra_dims.values(), *params_and_dim_lengths)
        case Transpose():
            return expand_dist_dims(dist.owner.inputs[0], extra_dims=extra_dims).transpose(
                ..., *dist.dims
            )
        case DimSymbolicRandomVariable():
            return op.rebuild_with_extra_dims(dist.owner, extra_dims)
        case _:
            raise NotImplementedError(f"expand_dist_dims not implemented for {dist} with op {op}")
