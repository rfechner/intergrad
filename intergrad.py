"""Capture intermediate activations and gradients of a jax function.

Following: https://github.com/jax-ml/jax/discussions/5336

1) walk the jaxpr and add a zero "perturbation" to every tagged equation output,
2) differentiate w.r.t. those perturbations: dL/d(perturbation at node z) == dL/dz.
"""

from collections.abc import Callable, Sequence
from functools import wraps
from typing import Any

import jax
import jax.numpy as jnp
from jax._src.util import safe_map
from jax.extend import core
from jax.extend.core import Jaxpr, JaxprEqn
from jaxtyping import Array

# Primitives that mean "call this sub-jaxpr with my inputs", and the param that
# holds the body. jax.jit lowers to pjit, which stores its body under "jaxpr"
# rather than "call_jaxpr" -- without this table a jitted sub-function is
# invisible to the interpreter and nothing inside it can ever be tagged.
_CALL_JAXPR_PARAM = {
    "pjit": "jaxpr",
    "jit": "jaxpr",
    "closed_call": "call_jaxpr",
    "core_call": "call_jaxpr",
    "remat2": "jaxpr",
    "checkpoint": "jaxpr",
    "custom_jvp_call": "call_jaxpr",
    "custom_vjp_call": "call_jaxpr",
    "custom_jvp_call_jaxpr": "fun_jaxpr",
    "custom_vjp_call_jaxpr": "fun_jaxpr",
}


def _resolve_call(eqn: JaxprEqn, n_invals: int | None = None):
    """Return ``(jaxpr, consts)`` if ``eqn`` just calls a sub-jaxpr, else None.

    Primitives with jaxpr-valued params that are *not* plain calls (scan, while,
    cond, ...) are deliberately not listed: their params encode loop/branch
    structure, so inlining them with the equation's inputs would be wrong.
    """
    key = _CALL_JAXPR_PARAM.get(eqn.primitive.name)
    if key is None or key not in eqn.params:
        key = "call_jaxpr" if "call_jaxpr" in eqn.params else None
    if key is None:
        return None

    sub = eqn.params[key]
    if isinstance(sub, core.ClosedJaxpr):
        subjaxpr, consts = sub.jaxpr, list(sub.consts)
    elif isinstance(sub, Jaxpr):
        subjaxpr, consts = sub, []
    else:
        return None

    # Some call primitives (e.g. custom_jvp_call with num_consts > 0) do not map
    # their inputs 1:1 onto the body's invars. Bind those opaquely instead.
    if n_invals is not None and len(subjaxpr.invars) != n_invals:
        return None
    return subjaxpr, consts


def _contains_tagged(jaxpr: Jaxpr, is_tagged: Callable[[JaxprEqn], bool]) -> bool:
    """Whether any equation in ``jaxpr`` (or a sub-jaxpr it calls) is tagged."""
    for eqn in jaxpr.eqns:
        if is_tagged(eqn):
            return True
        call = _resolve_call(eqn)
        if call is not None and _contains_tagged(call[0], is_tagged):
            return True
    return False


def _eval_jaxpr(
    jaxpr: Jaxpr,
    consts: Sequence[Any],
    args: Sequence[Any],
    is_tagged: Callable[[JaxprEqn], bool] | None = None,
    hook: Callable[[JaxprEqn, list[Array]], list[Array]] | None = None,
) -> list[Array]:
    """Interpret a jaxpr, letting ``hook`` observe/replace tagged outputs.

    Equations are bound as-is (which preserves custom JVP/VJP rules and the jit
    boundary); we only descend into a sub-jaxpr when it actually contains a
    tagged equation. A tagged equation is treated as a leaf: we never look
    inside it, so e.g. relu is tagged once and not again for its inner pjit.
    """
    env: dict[Any, Any] = {}

    def read(var):
        # Literals are values baked into the Jaxpr
        if isinstance(var, core.Literal):
            return var.val
        return env[var]

    def write(var, val):
        env[var] = val

    # Bind args and consts to environment
    safe_map(write, jaxpr.invars, args)
    safe_map(write, jaxpr.constvars, consts)

    for eqn in jaxpr.eqns:
        invals = safe_map(read, eqn.invars)
        tagged = bool(is_tagged(eqn)) if is_tagged is not None else False

        call = None if tagged or is_tagged is None else _resolve_call(eqn, len(invals))
        if call is not None and _contains_tagged(call[0], is_tagged):
            outvals = _eval_jaxpr(call[0], call[1], invals, is_tagged, hook)
        else:
            subfuns, bind_params = eqn.primitive.get_bind_params(eqn.params)
            outvals = eqn.primitive.bind(*subfuns, *invals, **bind_params)

        if not eqn.primitive.multiple_results:
            outvals = [outvals]
        if tagged and hook is not None:
            outvals = hook(eqn, outvals)

        safe_map(write, eqn.outvars, outvals)

    # Read the final result of the Jaxpr from the environment
    return safe_map(read, jaxpr.outvars)


def flat_eval_jaxpr(jaxpr: Jaxpr, consts: list[Any], *args) -> list[Array]:
    """Evaluate a Jaxpr on flat args.

    Args:
        jaxpr (Jaxpr): The Jaxpr to be evaluated.
        consts (List[Any]): Constants used in the Jaxpr.
        args: invars to jaxpr

    Returns:
        List[Array]: The output values of the Jaxpr.
    """
    return _eval_jaxpr(jaxpr, consts, args)

def _validate_specs(specs):
    if not specs:
            msg = (
                "grad_tag matched no equation, so there is nothing to differentiate. "
                "Note that jax.jit'ed sub-functions are inlined only when they "
                "contain a tagged equation; check your tag against "
                "jax.make_jaxpr(fun)(*args)."
            )
            raise ValueError(msg)
    for spec in specs:
        if not jnp.issubdtype(spec.dtype, jnp.inexact):
            msg = (
                f"grad_tag matched an equation with non-differentiable dtype "
                f"{spec.dtype}; perturbations must be float or complex."
            )
            raise TypeError(msg)
    
def flat_inject(
    jaxpr: Jaxpr, consts: list[Any], act_tag: Callable, grad_tag: Callable, *args
) -> tuple[list[Array], list[Array]]:
    """Inject perturbations into the Jaxpr and collect intermediate acts and grads.

    Args:
        jaxpr (Jaxpr): The Jaxpr to be transformed.
        consts (List[Any]): Constants used in the Jaxpr.
        act_tag (Callable): Predicate on a JaxprEqn; its first output is
            recorded as an activation.
        grad_tag (Callable): Predicate on a JaxprEqn; a perturbation is added to
            its first output and the gradient w.r.t. that perturbation returned.
        args: invars to jaxpr

    Returns:
        Tuple[List[Array], List[Array]]: A tuple containing:
            - A list of tagged activations.
            - A list of gradients w.r.t. the tagged (pre-)activations.

    Both lists follow the order in which the equations are visited. The jaxpr
    must have a single scalar output, since it is differentiated.
    """

    def is_tagged(eqn: JaxprEqn) -> bool:
        return bool(act_tag(eqn)) or bool(grad_tag(eqn))

    def run(perts, args, collect_specs):
        """One interpretation; returns (output, activations, leftover perts)."""
        activations: list[Array] = []
        specs: list[Array] = []
        pert_iter = iter(perts)

        def hook(eqn, outvals):
            if act_tag(eqn):
                activations.append(outvals[0])
            if grad_tag(eqn):
                if collect_specs:
                    specs.append(outvals[0])
                else:
                    outvals = [outvals[0] + next(pert_iter), *outvals[1:]]
            return outvals

        outs = _eval_jaxpr(jaxpr, consts, args, is_tagged, hook)
        if len(outs) != 1:
            msg = (
                f"intergrad differentiates the function output, so it must be a "
                f"single scalar; got {len(outs)} outputs."
            )
            raise TypeError(msg)
        return outs[0], activations, specs, pert_iter

    # 1) abstract pass: shapes/dtypes of the perturbations, without any FLOPs.
    specs = jax.eval_shape(lambda *a: run((), a, True)[2], *args)
    _validate_specs(specs)
    perturbations = [jnp.zeros(spec.shape, spec.dtype) for spec in specs]

    # 2) real pass: differentiate w.r.t. the perturbations, collecting the
    #    activations from the same trace (has_aux) rather than a second forward.
    def perturbed_fn(perts, *args):
        out, activations, _, pert_iter = run(perts, args, False)
        if next(pert_iter, None) is not None:
            msg = "perturbation count changed between passes; is a tag non-deterministic?"
            raise RuntimeError(msg)
        return out, activations

    grads, activations = jax.grad(perturbed_fn, has_aux=True)(perturbations, *args)
    return activations, grads


def default_gradient_tag(eqn: JaxprEqn) -> bool:
    """Tag the bias add of a linear layer. Note: this will tag *every* add primitive output."""
    return eqn.primitive.name == "add"


def default_activation_tag(eqn: JaxprEqn) -> bool:
    """Tag the output of a ``jax.nn.relu`` call."""
    call = _resolve_call(eqn)
    if call is None:
        return False
    if eqn.params.get("name") == "relu":  # pjit[name=relu]
        return True
    subeqns = call[0].eqns  # custom_jvp_call wrapping pjit[name=relu]
    return len(subeqns) > 0 and subeqns[0].params.get("name") == "relu"


def intergrad(
    fun: Callable,
    act_tag: Callable = default_activation_tag,
    grad_tag: Callable = default_gradient_tag,
) -> Callable:
    r"""Function transformation that captures intermediate activations and gradients.

    Args:
        fun (Callable): The function to be transformed. It should accept
            parameters and inputs, and return a scalar.
        act_tag (Callable): Predicate on a JaxprEqn deciding which outputs are
            returned as activations. Defaults to relu outputs.
        grad_tag (Callable): Predicate on a JaxprEqn deciding which gradients
            are returned. Defaults to the bias add of a linear layer.

    Returns:
        Callable: A function that, when called, returns the intermediate
        activations and gradients.

    Usage:
        ```python
        graph, params = nnx.split(model)
        def celoss(params, x, y):
            logits = nnx.merge(graph, params)(x)
            return -(y * jax.nn.log_softmax(logits)).mean()

        intergrad_jit = jax.jit(jax.vmap(intergrad(celoss), \\
                            in_axes=(None, 0, 0)))
        acts, grads = intergrad_jit(params, x, y)
        ```

    """

    @wraps(fun)
    def wrapped(*args, **kwargs):
        closed_jaxpr = jax.make_jaxpr(fun)(*args, **kwargs)
        # make_jaxpr flattens (args, kwargs); match that order exactly.
        flatargs = jax.tree.leaves((args, kwargs))
        return flat_inject(
            closed_jaxpr.jaxpr, closed_jaxpr.literals, act_tag, grad_tag, *flatargs
        )

    return wrapped