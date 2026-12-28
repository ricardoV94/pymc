(logprob-internals)=
# How PyMC derives log probabilities

Start with a graph that draws random variables. Given values for some of its
expressions, how can PyMC build a graph that scores those values? This guide
follows one example through `pymc/logprob/` and shows where to add a rewrite.
For the probability formula of a new distribution, see
{doc}`implementing_distribution`.

## Follow a shared random variable

Suppose $X$ is standard normal, $Y = \exp(X)$, and $Z$ is normal with mean
$X$ and standard deviation one. We observe $Y$ and $Z$. We need the density
of $Y$ and the density of $Z$ conditional on $Y$.

```python
import numpy as np
import pytensor
import pytensor.tensor as pt

from pymc.logprob import conditional_logp

x = pt.random.normal(name="x")
y = pt.exp(x)
z = pt.random.normal(loc=x, name="z")
y_value, z_value = pt.scalars("y_value", "z_value")

terms = conditional_logp({y: y_value, z: z_value})
score = pytensor.function([y_value, z_value], [terms[y_value], terms[z_value]])
```

For $y > 0$, the observation determines $x = \log y$. That inverse appears
in two places, for different reasons.

| Term | How it uses the inverse | Result, with $\phi$ the standard normal density |
|---|---|---|
| `terms[y_value]` | Change variables from $X$ to $Y$ | $\log \phi(\log y) - \log y$ |
| `terms[z_value]` | Substitute the known mean into the distribution of $Z$ | $\log \phi(z - \log y)$ |

At $y=e$ and $z=1$, the first term includes a log Jacobian of $-1$.
The second term evaluates a normal density at its mean.

```python
log_phi_zero = -0.5 * np.log(2 * np.pi)
np.testing.assert_allclose(
    score(np.e, 1.0), [log_phi_zero - 1.5, log_phi_zero], rtol=1e-6
)
```

Two kinds of information travel through the graph.

* A **binding** pairs an expression with its known value.
  Other expressions that depend on it can use that value. Recovering $X$
  from $Y$ gives us a binding for $X$ without adding a third density term.
* A **query** asks for a particular probability calculation at a point.
  A query can result in more queries. For example, the probability of a
  clipped value at its lower bound may require a CDF at the bound. The
  threshold gives us no observation of the original draw.

## Choose an entry point

* `pm.logp`, `pm.logcdf`, `pm.logccdf` and `pm.icdf` first try the registered
  distribution method. If it raises `NotImplementedError`, `_infer_probability`
  in `basic.py` builds a query. Only the logp fallback also supplies a
  value to condition on.
* `conditional_logp(rv_values)` requests the factors of one joint density
  and supplies the same mapping for conditioning. Its result is keyed by the
  **value variables**. An unspecified random ancestor can remain in a
  conditional graph. PyMC warns about this by default.
* `Model.logp` calls `transformed_conditional_logp` for the requested random
  variables. It passes the model's full mappings of values and transforms.
  The function returns terms in the requested order. The model handles
  potentials and the optional sum separately.

## Trace the rewrites

`rewrite_logprob_queries` in `rewriting.py` creates a PyTensor `FunctionGraph`
with one output per query. A temporary `Binding(rv, value)` output records
each observation and contributes no logp. The binding and the logp query
for that expression share a fresh symbolic input. If the caller asks for
the logp at a different point, PyMC substitutes that point in the resulting
term alone. Other terms still use the observation.

### 1. Substitute observations and recover inputs

`seed_conditioning` substitutes values at consumer inputs.
It protects the expression being queried. Replacing the first input of
`LogprobQuery(y, y_value)` with `y_value` would erase the distribution we
need to score.

Early rewrites, canonicalization and the algebraic rewrites put expressions
in forms the inversion rules recognize. For example, subtraction can become
addition with a negated input. The conditioning pass then applies local
inversion rules until they recover no further values.

In the example, `invert_elemwise` in `transforms.py` recovers
`x = log(y_value)`. The conditioning pass substitutes this value into the mean
of `z`. It preserves the input of the exponential that established the
inverse, so the query for `y` can still reach the original normal draw.

An inversion rule takes a node and the known values of its outputs. It
returns a mapping from inputs to recovered values. For example, the
rule for a dimension shuffle in `tensor.py` undoes the permutation.

```python
@register_inversion("tensor")
@inversion_rewriter([DimShuffle])
def invert_dimshuffle(node, value):
    [inp] = node.inputs
    return {inp: inverse_dimshuffle(node.op, value)}
```

An inverse must determine a compatible value. Observing $|X|$ alone, for
example, leaves the sign unknown. A density rule may sum over inverse
branches even when a conditioning rule cannot recover a unique input.

An `IfElse` can determine different values in each branch. Suppose we
observe `ifelse(g, x, y) = a` and `x + y = b`. The true branch gives
`x = a` and the false branch gives `x = b - a`. The rewrite runs the
same inference in a temporary graph for each branch. A downstream
distribution can then use `ifelse(g, a, b - a)` for `x`.

### 2. Identify measurable expressions

The measurable rewrites recognize tensor operations for which PyMC can
derive a probability. They replace ordinary Ops with measurable versions,
forming the measurable intermediate representation (IR). In our example,
the exponential becomes a `MeasurableTransform`. Specialization and a
second canonicalization pass follow.

Two properties in `abstract.py` matter when writing these rules.

* `get_support_axes` identifies the axes of a single event in the current
  tensor layout. A vector of independent scalar draws has support axes
  `()`. A single multivariate normal vector has support axes `(0,)`.
  Their logps have different ranks. A dimension shuffle can move a support
  axis away from the rightmost position.
* `get_measure_kind` distinguishes continuous, discrete, mixed and unknown
  measures. A discrete draw cast to a float can still have point masses.
  For instance, truncation to $[L,U]$ needs $F(U)-P(X<L)$. Subtracting
  $F(L)$ would lose the mass at $L$.

### 3. Rewrite probability queries

`LogprobQuery`, `LogCDFQuery`, `LogCCDFQuery` and `ICDFQuery` each take an
expression and a value. A query can carry a placeholder output type while
its shape is unknown. Use `with_inferred_result_type` when the support axes
are known. Density queries remove support axes and preserve extra leading
evaluation axes. Quantile queries retain the support axes.

In the example, the exponential rule asks for the normal logp at
`log(y_value)` and adds the log Jacobian. It also checks the domain of the
observed value. The query for `z` already has its mean in terms of
`y_value`.

For a single-output rewrite, the complete bitwise rule in `binary.py`
illustrates the interface.

```python
@register_logprob_query("bitwise")
@query_rewriter(MeasurableBitwise, LogprobQuery)
def measurable_bitwise_query(query, expr, value):
    op, base_rv = expr.owner_op_and_inputs
    return query.with_inferred_result_type(base_rv, invert(value), op.supp_axes)
```

`"bitwise"` is a rewrite database tag. The decorator below it selects the
Op that produced the expression and the query types the rule accepts.
Omitting the query types matches all four. Return one replacement variable
or `None` to decline the rewrite. Use a PyTensor `node_rewriter` directly
when the rule needs other graph clients or must replace several outputs.

### 4. Coordinate outputs and call the distribution

When an Op produces several random variables, its logp can require all
their values. A query supplies the value for the variable it asks about.
The other values come from bindings. Suppose we know
`a = 2` and `b = -3`. Asking for the logp of `a` at 5 evaluates the joint
logp at `(5, -3)` and returns the factor for `a`. A separate query for
`b` at 7 uses `(2, 7)`. Neither query changes what we condition on.

The same rule applies to split tensors. To score one piece,
`measurable_split` joins its requested value with the known values of
the other pieces and queries the original tensor. `scan.py` has separate
rules for recurrent outputs and their initial states.

:::{note} Selecting a factor from a joint distribution
For a partially observed Dirichlet row, `PartialObservedRV` exposes the
observed and missing entries as two outputs. Its logp rejoins both values,
scores the full row once, and assigns the joint factor to the observed
output and an empty factor to the missing output.

`model.logp(vars=model.observed_RVs)` requests only the observed factor.
The model still supplies the value of the missing entries. Selecting a
factor does not integrate out the other output.
:::

A query remains unresolved if a required sibling value is unavailable.
For example, observing $|a|$ and $b$ leaves two possible values of $a$.
If the factor for $b$ depends on $a$, summing over signs requires both
joint densities. Pairing the query for $b$ with an arbitrary sign would
give the wrong result. By default unresolved queries raise
`NotImplementedError`.

### 5. Account for the model's value transforms

The model may use an unconstrained value variable for sampling. Before
query construction, `transformed_conditional_logp` applies each value
transform's `backward` method to obtain constrained values. After rewriting,
it aligns the factor and Jacobian shapes and adds the requested Jacobians
when `jacobian=True`. A final cleanup lowers remaining IR operations and
checks for unexpected random variables.

The exponential in our example belongs to the generative model. Its density
still requires the change of variables when `Model.logp(jacobian=False)`
disables the sampler's value-transform Jacobians.

## Inspect an unresolved query

To see which operation still needs a rule, call the graph builder directly
with `raise_unsolved_queries=False`. In the running example, ask only for
the density of `z` while keeping the observation of `y`.

```python
from pymc.logprob.abstract import logprob_query
from pymc.logprob.rewriting import rewrite_logprob_queries

[z_term] = rewrite_logprob_queries(
    [logprob_query(z, z_value)],
    rv_values={y: y_value, z: z_value},
    raise_unsolved_queries=False,
)
pytensor.dprint(z_term)
```

Look for the logarithm of `y_value` in the mean of the normal density.
There should be no Jacobian for `y` in this term. If a query survives in
another example, inspect its first input to identify the producer. For a
multi-output producer, check which outputs had queries or known values.
An unresolved query is a debugging aid and cannot be evaluated.

## Check a new rule

1. Decide whether the operation can recover a unique input, can answer a
   probability query, or can do both. Test the two responsibilities separately.
2. Compare individual factors and their sum with an analytical reference.
   Include a downstream consumer of the recovered value. A correct sum alone
   can hide a factor assigned to the wrong output.
3. For shared outputs, exercise different query orders and a request for a
   subset of the terms. Check that auxiliary CDF or quantile arguments never
   become observations.
4. Compile the graph with symbolic value inputs. Check support axes, added
   batch axes and whether any random variables unexpectedly remain.

Start with `test_branching_and_invertibility` and
`test_transform_conditioning_on_inverted_value` in
`tests/logprob/test_basic.py`. The first combines a split, two different
transforms and a downstream consumer. The second isolates propagation of
one recovered value.
