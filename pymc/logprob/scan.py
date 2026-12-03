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

from collections.abc import Callable, Iterable
from copy import copy
from typing import cast

import numpy as np
import pytensor.tensor as pt

from pytensor.graph.fg import FunctionGraph
from pytensor.graph.rewriting.basic import node_rewriter
from pytensor.scan.op import Scan
from pytensor.scan.rewriting import scan_eqopt1, scan_eqopt2, scan_remove_unused
from pytensor.scan.utils import ScanArgs
from pytensor.tensor.basic import AllocEmpty
from pytensor.tensor.exceptions import NotScalarConstantError
from pytensor.tensor.random.type import RandomType
from pytensor.tensor.subtensor import (
    IncSubtensor,
    Subtensor,
    as_index_literal,
    indices_from_subtensor,
)
from pytensor.tensor.type import TensorType
from pytensor.tensor.variable import TensorVariable

from pymc.logprob.abstract import (
    LogprobQuery,
    MeasurableOp,
    MeasureKind,
    get_measure_kind,
    get_support_axes,
)
from pymc.logprob.basic import conditional_logp
from pymc.logprob.rewriting import (
    final_ir_rewrites_db,
    logprob_rewrites_basic_query,
    logprob_rewrites_db,
    measurable_ir_rewrites_db,
)
from pymc.logprob.utils import check_potential_measurability, replace_rvs_by_values


class MeasurableScan(MeasurableOp, Scan):
    """Scan with measure metadata for its sequence outputs."""

    def __init__(self, base_op, output_supp_axes, output_measure_kinds, step_measure_kinds):
        self.output_supp_axes = output_supp_axes
        self.output_measure_kinds = output_measure_kinds
        self.step_measure_kinds = step_measure_kinds
        inner_graph = base_op.fgraph.unfreeze()
        super().__init__(
            inner_graph.inputs,
            inner_graph.outputs,
            base_op.info,
            mode=base_op.mode,
            truncate_gradient=base_op.truncate_gradient,
            name=base_op.name,
            profile=base_op.profile,
            allow_gc=base_op.allow_gc,
            strict=base_op.strict,
        )

    def __str__(self):
        """Return a string representation of the object."""
        return f"Measurable{super().__str__()}"


class MeasurableScanTail(MeasurableOp, Subtensor):
    """The sequence of Scan steps with the initial taps removed."""

    __props__ = (*Subtensor.__props__, "supp_axes", "measure_kind")

    def __init__(self, idx_list, supp_axes, measure_kind):
        super().__init__(idx_list)
        self.supp_axes = supp_axes
        self.measure_kind = measure_kind


def convert_outer_out_to_in(
    input_scan_args: ScanArgs,
    outer_out_vars: Iterable[TensorVariable],
    new_outer_input_vars: dict[TensorVariable, TensorVariable],
    inner_out_fn: Callable[[dict[TensorVariable, TensorVariable]], Iterable[TensorVariable]],
) -> ScanArgs:
    r"""Convert outer-graph outputs into outer-graph inputs.

    Parameters
    ----------
    input_scan_args:
        The source `Scan` arguments.
    outer_out_vars:
        The outer-graph output variables that are to be converted into an
        outer-graph input.
    new_outer_input_vars:
        The variables used for the new outer-graph input computed for
        `outer_out_vars`.
    inner_out_fn:
        A function that takes the remapped outer-out variables and produces new
        inner-graph outputs.  This can be used to transform the
        `outer_out_vars`\s' corresponding inner-graph outputs into something
        else entirely, like log-probabilities.

    Outputs
    =======
    A `ScanArgs` object for a `Scan` in which `outer_out_vars` has been converted to an
    outer-graph input.
    """
    output_scan_args = copy(input_scan_args)
    inner_outs_to_new_inner_ins = {}

    # Map inner-outputs to outer-outputs
    old_inner_outs_to_outer_outs = {}

    for oo_var in outer_out_vars:
        var_info = output_scan_args.find_among_fields(
            oo_var, field_filter=lambda x: x.startswith("outer_out")
        )

        assert var_info is not None
        assert oo_var in new_outer_input_vars

        io_var = output_scan_args.get_alt_field(var_info, "inner_out")
        old_inner_outs_to_outer_outs[io_var] = oo_var

    # In this loop, we gather information about the new inner-inputs that have
    # been created and what their corresponding inner-outputs were, and we
    # update the outer and inner-inputs to reflect the addition of new
    # inner-inputs.
    for old_inner_out_var, oo_var in old_inner_outs_to_outer_outs.items():
        # Couldn't one do the same with `var_info`?
        inner_out_info = output_scan_args.find_among_fields(
            old_inner_out_var, field_filter=lambda x: x.startswith("inner_out")
        )

        output_scan_args.remove_from_fields(old_inner_out_var, rm_dependents=False)

        # Remove the old outer-output variable.
        # Not sure if this really matters, since we don't use the outer-outputs
        # when building a new `Scan`, but doing it keeps the `ScanArgs` object
        # consistent.
        output_scan_args.remove_from_fields(oo_var, rm_dependents=False)

        # Use the index for the specific inner-graph sub-collection to which this
        # variable belongs (e.g. index `1` among the inner-graph sit-sot terms)
        var_idx = inner_out_info.index

        # The old inner-output variable becomes the a new inner-input
        new_inner_in_var = old_inner_out_var.clone()
        if new_inner_in_var.name:
            new_inner_in_var.name = f"{new_inner_in_var.name}_vv"

        inner_outs_to_new_inner_ins[old_inner_out_var] = new_inner_in_var

        # We want to remove elements from both lists and tuples, because the
        # members of `ScanArgs` could switch from being `list`s to `tuple`s
        # soon
        def remove(x, i):
            return x[:i] + x[i + 1 :]

        # If we're replacing a [m|s]it-sot, then we need to add a new nit-sot
        add_nit_sot = False
        if inner_out_info.name.endswith("mit_sot"):
            inner_in_mit_sot_var = cast(
                tuple[int, ...], tuple(output_scan_args.inner_in_mit_sot[var_idx])
            )
            new_inner_in_seqs = (*inner_in_mit_sot_var, new_inner_in_var)
            new_inner_in_mit_sot = remove(output_scan_args.inner_in_mit_sot, var_idx)
            new_outer_in_mit_sot = remove(output_scan_args.outer_in_mit_sot, var_idx)
            new_inner_in_sit_sot = tuple(output_scan_args.inner_in_sit_sot)
            new_outer_in_sit_sot = tuple(output_scan_args.outer_in_sit_sot)
            add_nit_sot = True
        elif inner_out_info.name.endswith("sit_sot"):
            new_inner_in_seqs = (output_scan_args.inner_in_sit_sot[var_idx], new_inner_in_var)
            new_inner_in_sit_sot = remove(output_scan_args.inner_in_sit_sot, var_idx)
            new_outer_in_sit_sot = remove(output_scan_args.outer_in_sit_sot, var_idx)
            new_inner_in_mit_sot = tuple(output_scan_args.inner_in_mit_sot)
            new_outer_in_mit_sot = tuple(output_scan_args.outer_in_mit_sot)
            add_nit_sot = True
        else:
            new_inner_in_seqs = (new_inner_in_var,)
            new_inner_in_mit_sot = tuple(output_scan_args.inner_in_mit_sot)
            new_outer_in_mit_sot = tuple(output_scan_args.outer_in_mit_sot)
            new_inner_in_sit_sot = tuple(output_scan_args.inner_in_sit_sot)
            new_outer_in_sit_sot = tuple(output_scan_args.outer_in_sit_sot)

        output_scan_args.inner_in_mit_sot = list(new_inner_in_mit_sot)
        output_scan_args.inner_in_sit_sot = list(new_inner_in_sit_sot)
        output_scan_args.outer_in_mit_sot = list(new_outer_in_mit_sot)
        output_scan_args.outer_in_sit_sot = list(new_outer_in_sit_sot)

        if inner_out_info.name.endswith("mit_sot"):
            mit_sot_var_taps = cast(
                tuple[int, ...], tuple(output_scan_args.mit_sot_in_slices[var_idx])
            )
            taps = (*mit_sot_var_taps, 0)
            new_mit_sot_in_slices = remove(output_scan_args.mit_sot_in_slices, var_idx)
        elif inner_out_info.name.endswith("sit_sot"):
            taps = (-1, 0)
            new_mit_sot_in_slices = tuple(output_scan_args.mit_sot_in_slices)
        else:
            taps = (0,)
            new_mit_sot_in_slices = tuple(output_scan_args.mit_sot_in_slices)

        output_scan_args.mit_sot_in_slices = list(new_mit_sot_in_slices)

        taps, new_inner_in_seqs = zip(*sorted(zip(taps, new_inner_in_seqs), key=lambda x: x[0]))

        new_inner_in_seqs = tuple(output_scan_args.inner_in_seqs) + tuple(
            reversed(new_inner_in_seqs)
        )

        output_scan_args.inner_in_seqs = list(new_inner_in_seqs)

        slice_seqs = zip(-np.asarray(taps), [n if n < 0 else None for n in reversed(taps)])

        # XXX: If the caller passes the variables output by `pytensor.scan`, it's
        # likely that this will fail, because those variables can sometimes be
        # slices of the actual outer-inputs (e.g. `out[1:]` instead of `out`
        # when `taps=[-1]`).
        var_slices = [new_outer_input_vars[oo_var][b:e] for b, e in slice_seqs]
        n_steps = pt.min([pt.shape(n)[0] for n in var_slices])

        output_scan_args.n_steps = n_steps

        new_outer_in_seqs = tuple(output_scan_args.outer_in_seqs) + tuple(
            v[:n_steps] for v in var_slices
        )

        output_scan_args.outer_in_seqs = list(new_outer_in_seqs)

        if add_nit_sot:
            new_outer_in_nit_sot = (*output_scan_args.outer_in_nit_sot, n_steps)
        else:
            new_outer_in_nit_sot = tuple(output_scan_args.outer_in_nit_sot)

        output_scan_args.outer_in_nit_sot = list(new_outer_in_nit_sot)

    # Now, we can add new inner-outputs for the custom calculations.
    # We don't need to create corresponding outer-outputs, because `Scan` will
    # do that when we call `Scan.make_node`.  All we need is a consistent
    # outer-inputs and inner-graph spec., which we should have in
    # `output_scan_args`.
    remapped_io_to_ii = inner_outs_to_new_inner_ins
    new_inner_out_nit_sot = tuple(output_scan_args.inner_out_nit_sot) + tuple(
        inner_out_fn(remapped_io_to_ii)
    )
    output_scan_args.inner_out_nit_sot = list(new_inner_out_nit_sot)

    # Finally, we need to replace any lingering references to the new
    # internal variables that could be in the recurrent states needed
    # to compute the new nit_sots
    traced_outs = (
        output_scan_args.inner_out_mit_sot
        + output_scan_args.inner_out_sit_sot
        + output_scan_args.inner_out_nit_sot
    )
    traced_outs = replace_rvs_by_values(traced_outs, rvs_to_values=remapped_io_to_ii)
    # Update output mappings
    n_mit_sot = len(output_scan_args.inner_out_mit_sot)
    output_scan_args.inner_out_mit_sot = traced_outs[:n_mit_sot]
    offset = n_mit_sot
    n_sit_sot = len(output_scan_args.inner_out_sit_sot)
    output_scan_args.inner_out_sit_sot = traced_outs[offset : offset + n_sit_sot]
    offset += n_sit_sot
    n_nit_sot = len(output_scan_args.inner_out_nit_sot)
    output_scan_args.inner_out_nit_sot = traced_outs[offset : offset + n_nit_sot]

    return output_scan_args


def get_random_outer_outputs(
    scan_args: ScanArgs,
) -> list[tuple[int, TensorVariable, TensorVariable]]:
    """Get the measurable outputs of a `Scan` (well, its `ScanArgs`).

    Returns
    -------
    A tuple of tuples containing the index of each outer-output variable, the
    outer-output variable itself, and the inner-output variable that
    is an instance of `MeasurableOp` variable.
    """
    rv_vars = []
    for n, oo_var in enumerate(
        [o for o in scan_args.outer_outputs if not isinstance(o.type, RandomType)]
    ):
        oo_info = scan_args.find_among_fields(oo_var)
        io_type = oo_info.name[(oo_info.name.index("_", 6) + 1) :]
        inner_out_type = f"inner_out_{io_type}"
        io_var = getattr(scan_args, inner_out_type)[oo_info.index]
        if io_var.owner and isinstance(io_var.owner.op, MeasurableOp):
            rv_vars.append((n, oo_var, io_var))
    return rv_vars


def construct_scan(scan_args: ScanArgs, **kwargs) -> tuple[list[TensorVariable], dict]:
    scan_op = Scan(scan_args.inner_inputs, scan_args.inner_outputs, scan_args.info, **kwargs)
    node = scan_op.make_node(*scan_args.outer_inputs)
    updates = dict(zip(scan_args.outer_in_shared, scan_args.outer_out_shared))
    return node.outputs, updates


def get_initval_from_scan_tap_input(inp, n_initial) -> TensorVariable:
    """Get initval from the buffer allocated to tap (recurring) inputs.

    Raises ValueError, if input does not correspond to expected graph.
    """
    if not isinstance(inp.owner_op, IncSubtensor) or not inp.owner_op.set_instead_of_inc:
        raise ValueError

    idx_list = inp.owner.op.idx_list
    if not len(idx_list) == 1:
        raise ValueError

    [idx_slice] = idx_list
    if not (
        isinstance(idx_slice, slice)
        and idx_slice.start is None
        and idx_slice.stop is not None
        and idx_slice.step is None
    ):
        raise ValueError

    empty, initval, _ = inp.owner.inputs
    if not isinstance(empty.owner_op, AllocEmpty):
        raise ValueError

    # Canonicalization can replace a broadcastable initial tensor with a scalar.
    if initval.ndim != inp.ndim or (initval.type.shape[0] == 1 and n_initial != 1):
        initval = pt.broadcast_to(initval, (n_initial, *empty.owner.inputs[1:]))
    return initval


def scan_recurrence(node):
    """Map each recurring sequence to its history buffer and number of initial steps."""
    op = node.op
    return {
        out: (buffer, -min(taps))
        for out, buffer, taps in zip(
            op.outer_mitsot_outs(node.outputs) + op.outer_sitsot_outs(node.outputs),
            op.outer_mitsot(node.inputs) + op.outer_sitsot(node.inputs),
            op.info.mit_sot_in_slices + op.info.sit_sot_in_slices,
            strict=True,
        )
    }


def scan_tail_source(rv):
    """Return the raw Scan output for a slice that drops exactly the initial taps."""
    if not isinstance(rv.owner_op, Subtensor):
        return None

    raw, *indices = rv.owner.inputs
    if not isinstance(raw.owner_op, Scan):
        return None

    recurrence = scan_recurrence(raw.owner).get(raw)
    if recurrence is None:
        return None

    _, n_initial = recurrence
    try:
        index = tuple(map(as_index_literal, indices_from_subtensor(indices, rv.owner_op.idx_list)))
    except NotScalarConstantError:
        return None
    if index == (slice(n_initial, None),):
        return raw
    return None


@node_rewriter([Scan])
def find_measurable_scans(fgraph, node):
    op = node.op
    if isinstance(op, MeasurableScan) or op.info.as_while or op.info.n_mit_mot:
        return None
    if not check_potential_measurability(op.inner_outputs):
        return None

    # Inner recognition is only for metadata. Materialization uses the original
    # inner graph so it can condition on the actually queried outputs together.
    inner_graph = op.fgraph.unfreeze()
    inner_rewrites = logprob_rewrites_basic_query.excluding("logprob_queries", "final_ir_rewrites")
    logprob_rewrites_db.query(inner_rewrites).rewrite(inner_graph)
    output_axes = [None] * len(node.outputs)
    output_kinds = [None] * len(node.outputs)
    step_kinds = [None] * len(node.outputs)
    recurrence = scan_recurrence(node)
    sequence_outputs = (*recurrence, *op.outer_nitsot_outs(node.outputs))
    mapping = op.get_oinp_iinp_iout_oout_mappings()["inner_out_from_outer_out"]
    for out in sequence_outputs:
        idx = node.outputs.index(out)
        (inner_idx,) = mapping[idx]
        inner_rv = inner_graph.outputs[inner_idx]
        axes = get_support_axes(inner_rv)
        kind = get_measure_kind(inner_rv)
        if axes is not None:
            output_axes[idx] = tuple(axis + 1 for axis in axes)
        step_kinds[idx] = kind
        if out not in recurrence:
            output_kinds[idx] = kind
        else:
            buffer, _ = recurrence[out]
            if kind is not None and not check_potential_measurability([buffer]):
                # The full path also contains the fixed initial steps.
                output_kinds[idx] = (
                    MeasureKind.DISCRETE if kind == MeasureKind.DISCRETE else MeasureKind.MIXED
                )

    if all(axes is None for axes in output_axes) and all(kind is None for kind in step_kinds):
        return None
    measurable_op = MeasurableScan(op, tuple(output_axes), tuple(output_kinds), tuple(step_kinds))
    return measurable_op.make_node(*node.inputs).outputs


@node_rewriter([Subtensor])
def find_measurable_scan_tails(fgraph, node):
    if isinstance(node.op, MeasurableScanTail):
        return None

    raw = scan_tail_source(node.outputs[0])
    if raw is None or not isinstance(raw.owner_op, MeasurableScan):
        return None

    idx = raw.owner.outputs.index(raw)
    axes = get_support_axes(raw)
    kind = raw.owner_op.step_measure_kinds[idx]
    if axes is not None or kind is not None:
        return [MeasurableScanTail(node.op.idx_list, axes, kind)(*node.inputs)]
    return None


@node_rewriter([LogprobQuery])
def materialize_scan_queries(fgraph, node):
    expr, _ = node.inputs
    raw = scan_tail_source(expr)
    scan_node = expr.owner if raw is None else raw.owner
    if scan_node is None or not isinstance(op := scan_node.op, Scan):
        return None
    if op.info.as_while or op.info.n_mit_mot:
        return None

    recurrence = scan_recurrence(scan_node)
    sequence_outputs = (*recurrence, *op.outer_nitsot_outs(scan_node.outputs))
    values = {}
    queries = []
    initial_checks = {}
    for out in sequence_outputs:
        candidates = [out]
        if out in recurrence:
            candidates.extend(
                client.outputs[0]
                for client, index in fgraph.clients[out]
                if index == 0
                and isinstance(client.op, Subtensor)
                and scan_tail_source(client.outputs[0]) is out
            )
        clients = [
            client
            for candidate in candidates
            for client, index in fgraph.clients[candidate]
            if index == 0 and isinstance(client.op, LogprobQuery)
        ]
        if not clients:
            continue
        if len(clients) != 1:
            return None

        query = clients[0]
        rv, value = query.inputs
        # The logp Scan reads axis 0 as time and passes the remaining axes to one step.
        # An extra leading batch axis would be read as time.
        if value.ndim != rv.ndim:
            return None
        if out in recurrence:
            buffer, n_initial = recurrence[out]
            try:
                initial = get_initval_from_scan_tap_input(buffer, n_initial)
            except ValueError:
                return None
            if rv is out:
                axes = get_support_axes(out)
                if axes is None or check_potential_measurability([initial]):
                    return None
                initial_matches = pt.eq(value[:n_initial], initial).all(axis=axes)
                initial_checks[query] = pt.where(initial_matches, 0.0, -np.inf)
                value = value[n_initial:]
            value = pt.concatenate([initial, value], axis=0)

        queries.append(query)
        values[out] = value

    if node not in queries:
        return None

    # ScanArgs clones the frozen inner graph before substituting the observations.
    scan_args = ScanArgs.from_node(scan_node, clone=True)

    def inner_logps(inner_values):
        if len(inner_values) != len(queries):
            raise NotImplementedError("Multiple Scan queries on the same inner output")
        return conditional_logp(inner_values, warn_rvs=False).values()

    try:
        logp_args = convert_outer_out_to_in(scan_args, values, values, inner_logps)
    except NotImplementedError:
        return None

    n_queries = len(queries)
    logp_outputs, _ = construct_scan(logp_args, mode=op.mode)
    logp_node = logp_outputs[0].owner
    factors = logp_node.op.outer_nitsot_outs(logp_outputs)[-n_queries:]
    # Keep only the outputs and recurrent state needed by the requested factors.
    logp_graph = FunctionGraph(outputs=factors, clone=False)
    if pruned := scan_remove_unused.transform(logp_graph, logp_node):
        factors = [pruned.get(factor, factor) for factor in factors]
    if check_potential_measurability(factors[0].owner.op.inner_outputs):
        return None

    replacements = {}
    for query, term in zip(queries, factors, strict=True):
        if query in initial_checks:
            term = pt.concatenate([initial_checks[query].astype(term.dtype), term], axis=0)
        [output] = query.outputs
        if isinstance(query.op.result_type, TensorType):
            term = output.type.filter_variable(term.astype(output.dtype))
        replacements[output] = term
    return replacements


measurable_ir_rewrites_db.register("find_measurable_scans", find_measurable_scans, "basic", "scan")
measurable_ir_rewrites_db.register(
    "find_measurable_scan_tails", find_measurable_scan_tails, "basic", "scan"
)
final_ir_rewrites_db.register("materialize_scan_queries", materialize_scan_queries, "basic", "scan")

# Add scan canonicalizations that aren't in the canonicalization DB
logprob_rewrites_db.register("scan_eqopt1", scan_eqopt1, "basic", "scan")
logprob_rewrites_db.register("scan_eqopt2", scan_eqopt2, "basic", "scan")
