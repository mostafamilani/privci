"""""Algorithms for estimating graphical models from marginal-based loss functions.

This module provides a flexible set of optimization algorithms, each sharing the
the same API.  The supported algorithms are:
    1. Mirror Descent [our recommended algorithm]
    2. L-BFGS (using back-belief propagation)
    3. Regularized Dual Averaging
    4. Interior Gradient

Each algorithm can be given an initial set of potentials, or can automatically
intialize the potentials to zero for you.  Any CliqueVector of potentials that
support the cliques of the marginal-based loss function can be used here.
"""

import numpy as np
from . import Domain, CliqueVector, Factor, LinearMeasurement
from . import marginal_oracles, marginal_loss, synthetic_data
from typing import Callable, Optional, Dict, List, Any
import jax
import jax.numpy as jnp
import chex
import attr
import optax

import sys, os
THIS_DIR = os.path.dirname(os.path.abspath(__file__))
CONSTRAINT_DIR = os.path.join(THIS_DIR, '..', '..', '..', 'utils')
sys.path.append(CONSTRAINT_DIR)

_DEFAULT_CALLBACK = lambda t, loss: print(loss) if t % 50 == 0 else None
jax.config.update("jax_enable_x64", True)

# API may change, we'll see
@attr.dataclass(frozen=True)
class GraphicalModel:
    potentials: CliqueVector
    marginals: CliqueVector
    total: chex.Numeric = 1

    def project(self, attrs: tuple[str, ...]) -> Factor:
        try:
            return self.marginals.project(attrs)
        except:
            return marginal_oracles.variable_elimination(
                self.potentials, attrs, self.total
            )

    def synthetic_data(self, rows: int | None = None):
        return synthetic_data.from_marginals(self, rows or self.total)

    @property
    def domain(self):
        return self.potentials.domain

    @property
    def cliques(self):
        return self.potentials.cliques


def minimum_variance_unbiased_total(measurements: list[LinearMeasurement]) -> float:
    # find the minimum variance estimate of the total given the measurements
    estimates, variances = [], []
    for M in measurements:
        y = M.noisy_measurement
        try:
            # TODO: generalize to support any linear measurement that supports total query
            if np.allclose(M.query(y), y):  # query = Identity
                estimates.append(y.sum())
                variances.append(M.stddev**2 * y.size)
        except:
            continue
    estimates, variances = np.array(estimates), np.array(variances)
    if len(estimates) == 0:
        return 1
    else:
        variance = 1.0 / np.sum(1.0 / variances)
        estimate = variance * np.sum(estimates / variances)
        return max(1, estimate)


def _initialize(domain, loss_fn, known_total, potentials):
    if isinstance(loss_fn, list):
        if known_total is None:
            known_total = minimum_variance_unbiased_total(loss_fn)
        loss_fn = marginal_loss.from_linear_measurements(loss_fn)
    elif known_total is None:
        raise ValueError("Must set known_total is giving a custom MarginalLossFn")

    if potentials is None:
        potentials = CliqueVector.zeros(domain, loss_fn.cliques)

    if not all(potentials.supports(cl) for cl in loss_fn.cliques):
        potentials = potentials.expand(loss_fn.cliques)

    return loss_fn, known_total, potentials

def mirror_descent(
    domain: Domain,
    loss_fn: marginal_loss.MarginalLossFn | list[LinearMeasurement],
    *,
    known_total: float | None = None,
    potentials: CliqueVector | None = None,
    marginal_oracle=marginal_oracles.message_passing_fast,
    stateful: bool = False,
    iters: int = 1000,
    stepsize: float | None = None,
    callback_fn: Callable[[CliqueVector], None] = lambda _: None,
):
    """Optimization using the Mirror Descent algorithm."""
    loss_fn, known_total, potentials = _initialize(
        domain, loss_fn, known_total, potentials
    )

    if not stateful:
        stateless_oracle = marginal_oracle
        marginal_oracle = lambda theta, total, state: (stateless_oracle(theta, total), state)
    elif stepsize is None:
        raise ValueError('Stepsize should be manually tuned when using a stateful oracle.')

    @jax.jit
    def update(theta, alpha, state = None):
        mu, state = marginal_oracle(theta, known_total, state)
        loss, dL = jax.value_and_grad(loss_fn)(mu)

        theta2 = theta - alpha * dL
        if stepsize is not None:
            return theta2, loss, alpha, mu, state

        mu2, _ = marginal_oracle(theta2, known_total, state)
        loss2 = loss_fn(mu2)

        sufficient_decrease = loss - loss2 >= 0.5 * alpha * dL.dot(mu - mu2)
        alpha = jax.lax.select(sufficient_decrease, 1.01 * alpha, 0.5 * alpha)
        theta = jax.lax.cond(sufficient_decrease, lambda: theta2, lambda: theta)
        loss = jax.lax.select(sufficient_decrease, loss2, loss)

        return theta, loss, alpha, mu, state

    alpha = 2.0 / known_total if stepsize is None else stepsize
    mu, state = marginal_oracle(potentials, known_total, state=None)
    for t in range(iters):
        potentials, loss, alpha, mu, state = update(potentials, alpha, state)
        callback_fn(mu)

    marginals, _ = marginal_oracle(potentials, known_total, state)
    return GraphicalModel(potentials, marginals, known_total)


def _optimize(loss_and_grad_fn, params, iters=250, known_total=None, callback_fn=lambda _: None):
    loss_fn = lambda theta: loss_and_grad_fn(theta)[0]

    @jax.jit
    def update(params, opt_state):
        # 1) compute loss & grad
        loss, grad = loss_and_grad_fn(params)
        grad_norm = jnp.sqrt(grad.dot(grad))

        # 2) one L-BFGS step
        updates, new_opt_state = optimizer.update(
            grad, opt_state, params,
            value=loss, grad=grad, value_fn=loss_fn
        )
        new_params = optax.apply_updates(params, updates)

        # 3) grab the line-search state as the last field of new_opt_state
        ls_state = new_opt_state[-1]

        # 4) extract the step_size
        lr = ls_state.linesearch_state.step_size

        return new_params, new_opt_state, loss, grad_norm, lr

    optimizer = optax.lbfgs(
        memory_size=1,
        linesearch=optax.scale_by_zoom_linesearch(128, max_learning_rate=1),
    )
    state = optimizer.init(params)
    prev_loss = float("inf")
    for t in range(iters):
        params, state, loss, grad_norm, lr = update(params, state)
        callback_fn(params)
        prev_loss = loss
    return params


def lbfgs(
    domain: Domain,
    loss_fn: marginal_loss.MarginalLossFn | list[LinearMeasurement],
    known_total: float | None = None,
    potentials: CliqueVector | None = None,
    marginal_oracle=marginal_oracles.message_passing_stable,
    iters: int = 1000,
    callback_fn: Callable[[CliqueVector], None] = lambda _: None,
):
    """Gradient-based optimization on the potentials (theta) via L-BFGS."""
    loss_fn, known_total, potentials = _initialize(
        domain, loss_fn, known_total, potentials
    )
    lambda_reg = 0.05

    def total_loss(theta):
        mu = marginal_oracle(theta, known_total)
        main_loss = loss_fn(mu)
        # No constraint passed here; regularizer becomes zero by default.
        reg_loss = calculate_regularizer_loss(theta, known_total, constraint=None)
        grad_main = jax.grad(lambda t: loss_fn(marginal_oracle(t, known_total)))(theta)
        return main_loss  # + lambda_reg * reg_loss (if you want it)

    theta_loss_and_grad = jax.value_and_grad(total_loss)
    theta_callback_fn = lambda theta: callback_fn(marginal_oracle(theta, known_total))
    potentials = _optimize(
        theta_loss_and_grad, potentials, iters=iters, known_total=known_total, callback_fn=theta_callback_fn)

    return GraphicalModel(
        potentials, marginal_oracle(potentials, known_total), known_total
    ), (1, 1, 1, 1)


def mle_from_marginals(
    marginals: CliqueVector,
    known_total: float,
    iters: int = 250,
    marginal_oracle=marginal_oracles.message_passing_stable,
    callback_fn=lambda *_: None,
) -> GraphicalModel:
    """Compute the MLE Graphical Model from the marginals."""
    def loss_and_grad_fn(theta):
        mu = marginal_oracle(theta, known_total)
        return -marginals.dot(mu.log()), mu - marginals

    potentials = CliqueVector.zeros(marginals.domain, marginals.cliques)
    potentials = _optimize(loss_and_grad_fn, potentials, iters=iters)
    return GraphicalModel(
        potentials, marginal_oracle(potentials, known_total), known_total
    )


def dual_averaging(
    domain: Domain,
    loss_fn: marginal_loss.MarginalLossFn | list[LinearMeasurement],
    lipschitz: float,
    known_total: float | None = None,
    potentials: CliqueVector | None = None,
    marginal_oracle=marginal_oracles.message_passing_stable,
    iters: int = 1000,
    callback_fn: Callable[[CliqueVector], None] = lambda _: None,
) -> GraphicalModel:
    """Optimization using the Regularized Dual Averaging (RDA) algorithm."""
    loss_fn, known_total, potentials = _initialize(
        domain, loss_fn, known_total, potentials
    )
    D = np.sqrt(domain.size() * np.log(domain.size()))  # upper bound on entropy
    Q = 0  # upper bound on variance of stochastic gradients
    gamma = Q / D

    L = lipschitz / known_total

    @jax.jit
    def update(w, v, gbar, c, beta):
        u = (1 - c) * w + c * v
        g = jax.grad(loss_fn)(u) / known_total
        gbar = (1 - c) * gbar + c * g
        theta = -t * (t + 1) / (4 * L + beta) * gbar
        v = marginal_oracle(theta, known_total)
        w = (1 - c) * w + c * v
        return w, v, gbar

    w = v = marginal_oracle(potentials, known_total)
    gbar = CliqueVector.zeros(domain, loss_fn.cliques)
    for t in range(1, iters + 1):
        c = 2.0 / (t + 1)
        beta = gamma * (t + 1) ** 1.5 / 2
        w, v, gbar = update(w, v, gbar, c, beta)
        callback_fn(w)

    return mle_from_marginals(w, known_total)


def interior_gradient(
    domain: Domain,
    loss_fn: marginal_loss.MarginalLossFn | list[LinearMeasurement],
    lipschitz: float | None = None,
    known_total: float | None = None,
    potentials: CliqueVector | None = None,
    marginal_oracle=marginal_oracles.message_passing_stable,
    iters: int = 1000,
    stepsize: float | None = None,
    callback_fn: Callable[[CliqueVector], None] = lambda _: None,
):
    """Optimization using the Interior Point Gradient Descent algorithm."""
    loss_fn, known_total, potentials = _initialize(
        domain, loss_fn, known_total, potentials
    )

    # Algorithm parameters
    c = 1
    sigma = 1
    l = sigma / lipschitz

    @jax.jit
    def update(theta, c, x, y, z):
        a = (((c * l) ** 2 + 4 * c * l) ** 0.5 - l * c) / 2
        y = (1 - a) * x + a * z
        c = c * (1 - a)
        g = jax.grad(loss_fn)(y)
        theta = theta - a / c / known_total * g
        z = marginal_oracle(theta, known_total)
        x = (1 - a) * x + a * z
        return theta, c, x, y, z

    x = y = z = marginal_oracle(potentials, known_total)
    gbar = CliqueVector.zeros(domain, loss_fn.cliques)
    theta = potentials
    for t in range(1, iters + 1):
        theta, c, x, y, z = update(theta, c, x, y, z)
        callback_fn(x)

    return mle_from_marginals(x, known_total)


def proximal_mirror_descent(
    domain: Domain,
    loss_fn: marginal_loss.MarginalLossFn | list[LinearMeasurement],
    *,
    known_total: float | None = None,
    potentials: CliqueVector | None = None,
    marginal_oracle=marginal_oracles.message_passing_fast,
    stateful: bool = False,
    iters: int = 1000,
    stepsize: float | None = None,
    callback_fn: Callable[[CliqueVector], None] = lambda _: None,
    cmi_ratio: float = 0.1,
    degree: int = 20,
    # NEW knob: maximum strength of CI regularizer
    lambda_max: float = 1.0,
    # NEW: optional constraint specification for regularizer (no globals)
    # Example: {"target": "income", "protected": "sex", "admissibles": [...], "inadmissibles": [...]}
    constraint: Optional[Dict[str, Any]] = None,
    reg_method: str = "CMI",     # "CMI" | "TVD" | "MI" | "HLD"
    tv_method: str = "infer",    # kept for compatibility; not used elsewhere
):
    """Optimization using Mirror Descent with an optional CI regularizer.

    Parameters
    ----------
    cmi_ratio : float
        Relative threshold for how far to reduce the regularizer loss
        compared to its peak (used for the adaptive stopping rule).
    degree : int
        Controls how quickly the regularization weight ramps up.
    lambda_max : float
        Maximum weight for the CI regularizer; this is the main external
        knob for the fairness–fidelity trade-off.
    """
    loss_fn, known_total, potentials = _initialize(
        domain, loss_fn, known_total, potentials
    )

    if not stateful:
        stateless_oracle = marginal_oracle
        marginal_oracle = lambda theta, total, state: (stateless_oracle(theta, total), state)
    elif stepsize is None:
        raise ValueError('Stepsize should be manually tuned when using a stateful oracle.')

    # Create a closure-friendly regularizer that captures the constraint as a constant (no globals)
    def _reg_fn(theta, total):
        return calculate_regularizer_loss(theta, total, constraint=constraint, method=reg_method, tv_method=tv_method)

    @jax.jit
    def update_6(
        theta,
        alpha,
        state=None,
        iteration: int = 0,
        reg_loss_max: float = 0.0,
        reg_started: bool = False,
        lambda_reg_prev: float = 0.0,
        should_stop_prev: bool = False,
        prev_total_grad_norm: float = 1e9,
        # tolerances:
        grad_tol: float = 1.02,    # allow up to 2% increase
        reg_min_ratio: float = 0.2,
        lambda_max: float = 1.0,
    ):
        # 1) Marginal step proposal
        mu, state = marginal_oracle(theta, known_total, state)
        loss_marg, dL_marg = jax.value_and_grad(loss_fn)(mu)
        marg_norm = jnp.sqrt(dL_marg.dot(dL_marg))
        dL_marg = dL_marg / marg_norm
        theta_marg = theta - alpha * dL_marg

        # 2) Regularizer pass on the half-step
        mu2, state = marginal_oracle(theta_marg, known_total, state)
        loss_reg, dL_reg = jax.value_and_grad(_reg_fn, argnums=0)(
            theta_marg, known_total
        )

        # update reg-loss peak & check CMI stop
        new_reg_loss_max = jnp.maximum(reg_loss_max, loss_reg)
        new_reg_started  = reg_started | (loss_reg < new_reg_loss_max - 1e-8)
        stop_reg         = new_reg_started & (loss_reg < reg_min_ratio * new_reg_loss_max)

        # schedule lambda_reg: ramp from 0 up to lambda_max
        lambda_reg_candidate = (iteration / degree) * lambda_max
        lambda_reg = jax.lax.select(
            should_stop_prev | stop_reg,
            lambda_reg_prev,
            lambda_reg_candidate
        )

        # 3) Compute total gradient norm at this proposal
        total_grad = dL_marg + lambda_reg * dL_reg
        total_grad_norm = jnp.sqrt(total_grad.dot(total_grad))

        # 4) Blowup check (only once we’ve entered Phase 2)
        blowup = new_reg_started & (total_grad_norm > grad_tol * prev_total_grad_norm)

        # 5) Final stop flag
        should_stop = should_stop_prev | stop_reg | blowup

        # 6) Conditionally perform the full update
        def do_full_update(_):
            return theta_marg - alpha * (lambda_reg * dL_reg)

        theta_next = jax.lax.cond(
            should_stop,
            lambda th: th,
            do_full_update,
            theta
        )

        return (
            theta_next,
            loss_marg,
            loss_reg,
            alpha,
            mu2,
            state,
            loss_marg + lambda_reg * loss_reg,
            total_grad_norm,
            marg_norm,
            jnp.sqrt(dL_reg.dot(dL_reg)),
            lambda_reg,
            new_reg_loss_max,
            new_reg_started,
            should_stop,
            total_grad_norm,   # for the next prev_total_grad_norm
        )

    # ——— setup before the loop ———
    alpha                = 0.01
    theta                = potentials
    reg_loss_max         = 0.0
    reg_started          = False
    lambda_reg_prev      = 0.0
    should_stop          = False
    prev_total_grad_norm = 1.0

    mu, state = marginal_oracle(theta, known_total, state=None)

    for t in range(iters):
        (
            theta,
            loss_marg,
            loss_reg,
            alpha,
            mu,
            state,
            total_loss,
            total_grad_norm,
            marg_norm,
            reg_norm,
            lambda_reg,
            reg_loss_max,
            reg_started,
            should_stop,
            prev_total_grad_norm,
        ) = update_6(
            theta,
            alpha,
            state=state,
            iteration=t,
            reg_loss_max=reg_loss_max,
            reg_started=reg_started,
            lambda_reg_prev=lambda_reg_prev,
            should_stop_prev=should_stop,
            prev_total_grad_norm=prev_total_grad_norm,
            grad_tol=1000,             # previously used relaxed tolerance
            reg_min_ratio=cmi_ratio,   # use provided ratio
            lambda_max=lambda_max,     # NEW: external knob for regularizer strength
        )
        # Debug prints are noisy; leave commented or keep if you need them.
        # print(f"Iter {t} | MargLoss {loss_marg} | RegLoss {loss_reg} | λ {lambda_reg} | TotGrad {total_grad_norm}")
        callback_fn(mu)
        lambda_reg_prev = lambda_reg
        if should_stop:
            should_stop = False  # latch behavior preserved

    marginals, _ = marginal_oracle(theta, known_total, state)
    return GraphicalModel(theta, marginals, known_total), \
        (loss_marg, loss_reg, total_grad_norm, lambda_reg)


# ===================== Regularizer & helpers (no globals) =====================

def calculate_regularizer_loss(
    theta,
    total,
    constraint: Optional[Dict[str, Any]] = None,
    *,
    method: str = "CMI",       # "CMI" | "TVD" | "MI" | "HLD"
    tv_method: str = "infer",  # kept for compatibility     (not used elsewhere)
):
    """
    Regularizer loss based on conditional independence between:
      X = protected, Y = target, Z = admissibles (a list).
    `constraint` is a dict: {"target": str, "protected": str,
                             "admissibles": List[str], "inadmissibles": List[str] (optional)}
    If `constraint` is None or ill-formed, returns 0.0 (no regularization).
    """
    # If no constraint provided, be a no-op (keeps backward compatibility and avoids NameError).
    if not constraint or "target" not in constraint or "protected" not in constraint:
        return jnp.array(0.0, dtype=jnp.float64)

    target_attr: str = constraint["target"]
    protected_attr: str = constraint["protected"]
    admissibles: List[str] = list(constraint.get("admissibles", []))

    def marginal_inference(theta, attrs, total):
        return marginal_oracles.variable_elimination(theta, tuple(attrs), total)

    # Build constraint [[X],[Y],Z] with X=protected, Y=target, Z=admissibles
    cons = [[protected_attr], [target_attr], admissibles]

    # Counts/probabilities
    _count_XYZ = marginal_inference(theta, [*cons[0], *cons[1], *cons[2]], total)
    _count_Z   = marginal_inference(theta, cons[2], total)
    _count_XZ  = marginal_inference(theta, [*cons[0], *cons[2]], total)
    _count_YZ  = marginal_inference(theta, [*cons[1], *cons[2]], total)
    _count_XY  = marginal_inference(theta, [*cons[0], *cons[1]], total)
    _count_X   = marginal_inference(theta, cons[0], total)
    _count_Y   = marginal_inference(theta, cons[1], total)

    prob_Z  = jnp.array(_count_Z.dataprobs(False),  dtype=jnp.float64)
    prob_XZ = jnp.array(_count_XZ.dataprobs(False), dtype=jnp.float64)
    prob_YZ = jnp.array(_count_YZ.dataprobs(False), dtype=jnp.float64)
    prob_XYZ= jnp.array(_count_XYZ.dataprobs(False),dtype=jnp.float64)
    prob_XY = jnp.array(_count_XY.dataprobs(False), dtype=jnp.float64)
    prob_X  = jnp.array(_count_X.dataprobs(False),  dtype=jnp.float64)
    prob_Y  = jnp.array(_count_Y.dataprobs(False),  dtype=jnp.float64)

    prob_Z_b, prob_XZ_b, prob_YZ_b = align_shapes(prob_Z, prob_XZ, prob_YZ, prob_XYZ)
    prob_X_b, prob_Y_b = align_shapes_3(prob_X, prob_Y, prob_XY)

    if method == 'MI':
        return calculate_mutual_information_loss(prob_XY, prob_X_b, prob_Y_b)
    if method == 'CMI':
        return calculate_conditional_mutual_information(prob_XYZ, prob_XZ_b, prob_YZ_b, prob_Z_b)
    elif method == 'TVD':
        return calculate_total_variation_distance(prob_XYZ, prob_XZ_b, prob_YZ_b, prob_Z_b, method=tv_method)
    elif method == 'HLD':
        return calculate_hellinger_distance(prob_XYZ, prob_XZ_b, prob_YZ_b, prob_Z_b)
    else:
        raise ValueError("Method must be one of {'CMI','TVD','MI','HLD'}.")


def calculate_mutual_information_loss(prob_XY, prob_X_b, prob_Y_b):
    prob_X_reshaped = prob_X_b.reshape(-1, 1)
    prob_Y_reshaped = prob_Y_b.reshape(1, -1)
    mi_values = prob_XY * jnp.log2((prob_XY + 1e-12) / (prob_X_reshaped * prob_Y_reshaped + 1e-12))
    return jnp.sum(mi_values)

def calculate_conditional_mutual_information(prob_XYZ, prob_XZ_b, prob_YZ_b, prob_Z_b):
    cmi_values = prob_XYZ * jnp.log2((prob_XYZ * prob_Z_b + 1e-12) / (prob_XZ_b * prob_YZ_b + 1e-12))
    return jnp.sum(cmi_values)

def calculate_total_variation_distance(prob_XYZ, prob_XZ_b, prob_YZ_b, prob_Z_b, method='L1'):
    denom = jnp.clip(prob_Z_b, 1e-10, None)
    P_X_given_Z = prob_XZ_b / denom
    diff = (prob_XYZ) - (P_X_given_Z * prob_YZ_b)
    if method == 'L1':
        return 0.5 * jnp.sum(jnp.abs(diff))
    elif method == 'L2':
        return jnp.sqrt(jnp.sum(diff ** 2) + 1e-12)
    else:
        raise ValueError("Method must be either 'L1' or 'L2'.")

def calculate_hellinger_distance(prob_XYZ, prob_XZ_b, prob_YZ_b, prob_Z_b):
    prob_Z_b = jnp.clip(prob_Z_b, 1e-10, None)
    P_XY_Z = jnp.clip(prob_XYZ, 1e-10, None)
    P_X_Z = jnp.clip(prob_XZ_b, 1e-10, None)
    P_Y_Z = jnp.clip(prob_YZ_b / prob_Z_b, 1e-10, None)
    P_product = P_Y_Z * P_X_Z
    sqrt_diff = jnp.sqrt(P_XY_Z) - jnp.sqrt(P_product)
    return jnp.sqrt(jnp.sum(sqrt_diff ** 2) + 1e-12) / jnp.sqrt(2)

def align_shapes(prob_Z, prob_XZ, prob_YZ, prob_XYZ):
    shape_Z = prob_Z.shape
    shape_XZ = prob_XZ.shape
    shape_YZ = prob_YZ.shape
    shape_XYZ = prob_XYZ.shape
    num_X = len(shape_XYZ) - len(shape_YZ)
    num_Y = len(shape_YZ) - len(shape_Z)
    new_shape_Z = (1,) * num_X + (1,) * num_Y + shape_Z
    new_shape_XZ = shape_XZ[:num_X] + (1,) * num_Y + shape_XZ[num_X:]
    new_shape_YZ = (1,) * num_X + shape_YZ[:num_Y] + shape_YZ[num_Y:]
    return prob_Z.reshape(new_shape_Z), prob_XZ.reshape(new_shape_XZ), prob_YZ.reshape(new_shape_YZ)

def align_shapes_3(prob_X, prob_Y, prob_XY):
    shape_X = prob_X.shape
    shape_Y = prob_Y.shape
    len_X = len(shape_X)
    len_Y = len(shape_Y)
    aligned_X = prob_X.reshape(shape_X + (1,) * len_Y)
    aligned_Y = prob_Y.reshape((1,) * len_X + shape_Y)
    return aligned_X, aligned_Y
