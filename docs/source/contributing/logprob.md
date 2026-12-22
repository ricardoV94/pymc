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

* A **conditioning binding** says that an expression has a known value.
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
  conditioning binding.
* `conditional_logp(rv_values)` builds all the logp queries together and
  supplies the same mapping for conditioning. Its result is keyed by the
  **value variables**. An unspecified random ancestor can remain in a
  conditional graph. PyMC warns about this by default.
* `Model.logp` calls `transformed_conditional_logp` for the requested random
  variables. It passes the model's full mappings of values and transforms.
  The function returns terms in the requested order. The model handles
  potentials and the optional sum separately.

## Trace the rewrites

`rewrite_logprob_queries` in `rewriting.py` creates a PyTensor `FunctionGraph`.
It temporarily replaces supplied value expressions with input variables and
restores the original expressions after rewriting. Each query is an output.
Temporary `ValuedRV` outputs keep the conditioning bindings reachable.

### 1. Substitute observations and recover inputs

`ConditioningRewriter.seed_conditioning` substitutes values at consumer inputs.
It protects the expression being queried. Replacing the first input of
`LogprobQuery(y, y_value)` with `y_value` would erase the distribution we
need to score.

Early rewrites, canonicalization and the algebraic rewrites put expressions
in forms the inversion rules recognize. For example, subtraction can become
addition with a negated input. Inversion rules registered with
`register_inversion` then recover further bindings.

In the example, `invert_elemwise` in `transforms.py` recovers
`x = log(y_value)`. The conditioning pass substitutes this value into the mean
of `z`. It preserves the input of the exponential that established the
inverse, so the query for `y` can still reach the original normal draw.
The pass retains bindings only for Ops that are already measurable and
have multiple non-RNG outputs. A joint distribution can need a sibling's
value even when the caller requests only one factor.

An inverse must determine a compatible value. Observing $|X|$ alone, for
example, leaves the sign unknown. A density rule may sum over inverse
branches even when a conditioning rule cannot recover a unique input.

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

When several requested expressions share a producer, their queries may
reach it at different times. Suppose `a` and `b` are outputs of one Op and
the observations are `exp(a) = u` and `b + 1 = v`. The two rewrite paths
must meet at that Op with values `log(u)` and `v - 1`. Calling its joint
logp as soon as the first query arrives could miss the second value.

For registered joint distributions, `_joint_logprob` in `rewriting.py`
groups requests by evaluation point. One query per output can supply a
complete point. When conditioning values are available, each logp query
changes only its own coordinate.
For example, given `a = 2` and `b = -3`, three queries evaluate as follows.

| Query | Values passed to the joint logp | Factor returned |
|---|---|---|
| Score `b` at 1 | `(2, 1)` | Second |
| Score `a` at 5 | `(5, -3)` | First |
| Score `b` at −1 | `(2, -1)` | Second |

`materialize_rv_queries` calls the registered distribution logp once per
distinct point and returns the requested factors. The three queries above
require three calls. Downstream consumers of `a` still use 2. PyMC removes
any remaining bindings before returning the terms.

`measurable_split` in `tensor.py` runs earlier, while queries are still
moving through transforms. It waits for one query of the same kind per
piece, joins their values and queries the original tensor once. At that
stage, a missing query could still arrive through a transform. To avoid
building the joint logp twice, the rule leaves subset requests unresolved
even when all values are known. `scan.py` has separate rules for recurrent
outputs and their initial states.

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

### 5. Return to the model's value coordinates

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
