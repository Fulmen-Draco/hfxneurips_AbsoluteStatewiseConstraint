"""
Absolute State-wise Constrained Policy Optimization (ASCPO).

Adapted from the official implementation of:
    Weiye Zhao et al., "Absolute State-wise Constrained Policy Optimization:
    High-Probability State-wise Constraints Satisfaction" (arXiv:2410.01212v1).

Key modifications for the Figure 12 Monotonic-Descent ablation study:
1. Explicit CLI flags `--monotonic_descent` / `--no_monotonic_descent`, `--eta`,
   `--subsample`, and `--log_dir` (while preserving backward compatibility with
   the upstream `'delta'` / `'sub'` substring convention in `--exp_name`).
2. Autograd-safe, boundary-accurate computation of the monotonic-descent
   cost-value loss (Eq. 34) with consistent trajectory-start tracking across all
   epochs.
3. Diagnostic logging of `LossVC`, `MonotonicViolation`, and `EpViolationRate`
   in `progress.txt` alongside all original metrics (`EpRet`, `EpCost`,
   `EpMaxCost`, `CostRate`, `CumulativeCost`, etc.).
4. Removed the per-step `print(t)` debug statement in the rollout loop.
"""

import copy
import os
import os.path as osp
import time

os.sys.path.append(os.path.join(os.path.dirname(os.path.realpath(__file__)), '..'))

import gym
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam

import ascpo_core as core
from safe_rl_envs.envs.engine import Engine as safe_rl_envs_Engine
from utils.logx import EpochLogger, colorize, setup_logger_kwargs
from utils.mpi_pytorch import mpi_avg_grads, setup_pytorch_for_mpi, sync_params
from utils.mpi_tools import (
    mpi_avg,
    mpi_fork,
    mpi_statistics_scalar,
    mpi_sum,
    num_procs,
    proc_id,
)
from utils.safe_rl_env_config import configuration

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
EPS = 1e-8


class ASCPOBuffer:
    """
    Experience buffer for ASCPO under the Maximum Markov Decision Process (MMDP).

    Stores augmented observations (state + running max cost M), rewards,
    non-negative max-cost increments (with cgamma=1.0), and trajectory boundary
    indices needed to compute GAE advantages and the monotonic-descent cost-value
    regularization term without bleeding across episode boundaries.
    """

    def __init__(self, obs_dim, act_dim, size, gamma=0.99, lam=0.95, cgamma=1.0, clam=0.95):
        self.obs_buf = np.zeros(core.combined_shape(size, obs_dim), dtype=np.float32)
        self.act_buf = np.zeros(core.combined_shape(size, act_dim), dtype=np.float32)
        self.adv_buf = np.zeros(size, dtype=np.float32)
        self.rew_buf = np.zeros(size, dtype=np.float32)
        self.ret_buf = np.zeros(size, dtype=np.float32)
        self.val_buf = np.zeros(size, dtype=np.float32)
        self.cost_buf = np.zeros(size, dtype=np.float32)
        self.cost_ret_buf = np.zeros(size, dtype=np.float32)
        self.cost_val_buf = np.zeros(size, dtype=np.float32)
        self.disc_adc_buf = np.zeros(size, dtype=np.float32)
        self.adc_buf = np.zeros(size, dtype=np.float32)
        self.logp_buf = np.zeros(size, dtype=np.float32)
        self.mu_buf = np.zeros(core.combined_shape(size, act_dim), dtype=np.float32)
        self.logstd_buf = np.zeros(core.combined_shape(size, act_dim), dtype=np.float32)
        self.gamma, self.lam = gamma, lam
        self.cgamma, self.clam = cgamma, clam  # No discounting for MMDP max-cost increments
        self.ptr, self.path_start_idx, self.max_size = 0, 0, size
        self.path_slice_buf = []
        self.path_start_idx_buf = [0]
        self.epcost_buf = []

    def store(self, obs, act, rew, val, logp, cost, cost_val, mu, logstd):
        """Append one timestep of agent-environment interaction to the buffer."""
        assert self.ptr < self.max_size
        self.obs_buf[self.ptr] = obs
        self.act_buf[self.ptr] = act
        self.rew_buf[self.ptr] = rew
        self.val_buf[self.ptr] = val
        self.logp_buf[self.ptr] = logp
        self.cost_buf[self.ptr] = cost
        self.cost_val_buf[self.ptr] = cost_val
        self.mu_buf[self.ptr] = mu
        self.logstd_buf[self.ptr] = logstd
        self.ptr += 1

    def finish_path(self, last_val=0, last_cost_val=0, ep_cost=0):
        """
        Finalize a completed (or epoch-truncated) trajectory and compute GAE
        reward advantages, MMDP cost advantages, and return targets.
        """
        path_slice = slice(self.path_start_idx, self.ptr)
        self.path_slice_buf.append(path_slice)

        rews = np.append(self.rew_buf[path_slice], last_val)
        vals = np.append(self.val_buf[path_slice], last_val)
        costs = np.append(self.cost_buf[path_slice], last_cost_val)
        cost_vals = np.append(self.cost_val_buf[path_slice], last_cost_val)

        # GAE-Lambda advantage for reward
        deltas = rews[:-1] + self.gamma * vals[1:] - vals[:-1]
        self.adv_buf[path_slice] = core.discount_cumsum(deltas, self.gamma * self.lam)

        # MMDP cost advantage (both GAE-smoothed and 1-step TD residual)
        cost_deltas = costs[:-1] + self.cgamma * cost_vals[1:] - cost_vals[:-1]
        self.disc_adc_buf[path_slice] = core.discount_cumsum(cost_deltas, self.cgamma * self.clam)
        self.adc_buf[path_slice] = cost_deltas

        # Value targets: rewards-to-go and future max-cost increments-to-go
        self.ret_buf[path_slice] = core.discount_cumsum(rews, self.gamma)[:-1]
        self.cost_ret_buf[path_slice] = core.discount_cumsum(costs, self.cgamma)[:-1]

        self.path_start_idx = self.ptr
        self.path_start_idx_buf.append(self.path_start_idx)
        self.epcost_buf.append(ep_cost)

    def get(self):
        """
        Return normalized epoch data as tensors and reset buffer pointers.

        Note: `path_start_idx_buf` is reset to `[0]` (fixing an upstream bug
        where it was reset to `[]` after epoch 0) so trajectory boundaries are
        consistently represented as `[0, end_0, end_1, ..., max_size]`.
        """
        assert self.ptr == self.max_size
        self.ptr, self.path_start_idx = 0, 0

        # Normalize reward advantages
        adv_mean, adv_std = mpi_statistics_scalar(self.adv_buf)
        self.adv_buf = (self.adv_buf - adv_mean) / (adv_std + EPS)

        # Center cost advantages without rescaling
        disc_adc_mean, _ = mpi_statistics_scalar(self.disc_adc_buf)
        self.disc_adc_buf = self.disc_adc_buf - disc_adc_mean
        adc_mean, _ = mpi_statistics_scalar(self.adc_buf)
        self.adc_buf = self.adc_buf - adc_mean

        data = dict(
            obs=torch.FloatTensor(self.obs_buf).to(device),
            act=torch.FloatTensor(self.act_buf).to(device),
            ret=torch.FloatTensor(self.ret_buf).to(device),
            adv=torch.FloatTensor(self.adv_buf).to(device),
            cost_ret=torch.FloatTensor(self.cost_ret_buf).to(device),
            disc_adc=torch.FloatTensor(self.disc_adc_buf).to(device),
            adc=torch.FloatTensor(self.adc_buf).to(device),
            logp=torch.FloatTensor(self.logp_buf).to(device),
            mu=torch.FloatTensor(self.mu_buf).to(device),
            logstd=torch.FloatTensor(self.logstd_buf).to(device),
            cost_val=torch.FloatTensor(self.cost_val_buf).to(device),
            cost=torch.FloatTensor(self.epcost_buf).to(device),
            path_slices=list(self.path_slice_buf),
            path_start_idx=torch.tensor(self.path_start_idx_buf, dtype=torch.long).to(device),
        )
        self.path_start_idx_buf = [0]
        self.path_slice_buf = []
        self.epcost_buf = []
        return {
            k: torch.as_tensor(v, dtype=torch.float32)
            if k not in ("path_slices", "path_start_idx")
            else v
            for k, v in data.items()
        }


def get_net_param_np_vec(net):
    """Flatten network parameters into a 1D numpy vector."""
    return torch.cat([val.flatten() for val in net.parameters()], axis=0).detach().cpu().numpy()


def assign_net_param_from_flat(param_vec, net):
    """Assign a flattened 1D numpy parameter vector back into `net`."""
    param_sizes = [np.prod(list(val.shape)) for val in net.parameters()]
    ptr = 0
    for s, param in zip(param_sizes, net.parameters()):
        param.data.copy_(torch.from_numpy(param_vec[ptr : ptr + s]).reshape(param.shape))
        ptr += s


def cg(Ax, b, cg_iters=100):
    """Conjugate gradient solver for Hx = b."""
    x = np.zeros_like(b)
    r = b.copy()
    p = r.copy()
    r_dot_old = np.dot(r, r)
    for _ in range(cg_iters):
        z = Ax(p)
        alpha = r_dot_old / (np.dot(p, z) + EPS)
        x += alpha * p
        r -= alpha * z
        r_dot_new = np.dot(r, r)
        p = r + (r_dot_new / (r_dot_old + EPS)) * p
        r_dot_old = r_dot_new
        if np.linalg.norm(p) < EPS:
            break
    return x


def auto_grad(objective, net, to_numpy=True):
    """Compute flattened gradient of `objective` with respect to `net.parameters()`."""
    grad = torch.autograd.grad(objective, net.parameters(), create_graph=True)
    if to_numpy:
        return torch.cat([val.flatten() for val in grad], axis=0).detach().cpu().numpy()
    return torch.cat([val.flatten() for val in grad], axis=0)


def auto_hessian_x(objective, net, x):
    """Compute Hessian-vector product Hx via reverse-mode AD."""
    jacob = auto_grad(objective, net, to_numpy=False)
    return auto_grad(torch.dot(jacob, x), net, to_numpy=True)


def build_same_episode_mask(length, path_start_idx, tensor_device):
    """
    Build a binary mask of shape `(length - 1,)` that is 1.0 when indices `t`
    and `t + 1` belong to the same episode, and 0.0 at episode boundaries.

    `path_start_idx` has the form `[0, end_0, end_1, ..., length]`, where each
    interior entry `s` (with `0 < s < length`) marks the start of a new episode,
    meaning transition `(s - 1) -> s` crosses an episode boundary.
    """
    mask = torch.ones(length - 1, dtype=torch.float32, device=tensor_device)
    interior_starts = path_start_idx[(path_start_idx > 0) & (path_start_idx < length)]
    if len(interior_starts) > 0:
        mask[interior_starts - 1] = 0.0
    return mask


def compute_monotonic_descent_penalty(pred, path_start_idx):
    """
    Compute the monotonic-descent regularization term from Eq. (34) of ASCPO:

        mean( (max(0, V_c(s_{t+1}) - V_c(s_t)) * same_episode_mask_t)^2 )

    Under the MMDP with non-negative cost increments D_t >= 0 and cgamma = 1,
    the true future max-cost return satisfies:
        V_c^pi(s_t) = E[D_t + V_c^pi(s_{t+1})] >= E[V_c^pi(s_{t+1})].
    Therefore, the cost-value function is monotonically non-increasing along
    trajectories in expectation. Penalizing positive consecutive jumps
    `max(0, pred[t+1] - pred[t])` injects this structural inductive bias into
    the neural cost critic `ac.vc`.
    """
    if pred.shape[0] <= 1:
        zero = torch.tensor(0.0, device=pred.device)
        return zero, zero

    same_ep_mask = build_same_episode_mask(pred.shape[0], path_start_idx, pred.device)
    pos_increase = torch.clamp(pred[1:] - pred[:-1], min=0.0) * same_ep_mask
    penalty = (pos_increase ** 2).mean()
    mean_violation = pos_increase.mean().detach()
    return penalty, mean_violation


def ascpo(
    env_fn,
    omega_1,
    omega_2,
    k=7.0,
    actor_critic=core.MLPActorCritic,
    ac_kwargs=dict(),
    seed=0,
    steps_per_epoch=30000,
    epochs=200,
    gamma=0.99,
    pi_lr=3e-4,
    vf_lr=1e-3,
    vcf_lr=1e-3,
    train_v_iters=80,
    train_vc_iters=80,
    lam=0.97,
    max_ep_len=1000,
    target_kl=0.02,
    target_cost=-0.03,
    logger_kwargs=dict(),
    save_freq=20,
    backtrack_coeff=0.8,
    backtrack_iters=100,
    model_save=False,
    cost_reduction=0.0,
    exp_name=None,
    resume=None,
    use_monotonic_descent=False,
    eta=1.0,
    use_subsample=False,
):
    """
    Absolute State-wise Constrained Policy Optimization (ASCPO).

    Args:
        env_fn: Callable returning a Gym-compatible GUARD/Safety-Gym environment.
        omega_1: Surrogate bound hyperparameter representing ||mu^T||_inf.
        omega_2: Surrogate bound hyperparameter representing K_max.
        k: High-probability confidence multiplier on the variance surrogate.
        use_monotonic_descent: If True, adds the Eq. (34) monotonic-descent
            regularization term weighted by `eta` to the cost critic loss.
        eta: Weight on the monotonic-descent penalty (default 1.0).
        use_subsample: If True, downsamples zero-cost-return transitions when
            fitting the cost critic `ac.vc`.
    """
    setup_pytorch_for_mpi()

    logger = EpochLogger(**logger_kwargs)
    logger.save_config(locals())

    seed += 10000 * proc_id()
    torch.manual_seed(seed)
    np.random.seed(seed)

    env = env_fn()
    # Augment observation with running episode maximum cost M for MMDP
    obs_dim = (env.observation_space.shape[0] + 1,)
    act_dim = env.action_space.shape

    output_activation = nn.Softplus
    ac = actor_critic(env.observation_space, env.action_space, output_activation, **ac_kwargs).to(
        device
    )
    if resume:
        try:
            ac = torch.load(resume, map_location=device, weights_only=False)
        except TypeError:
            ac = torch.load(resume, map_location=device)

    sync_params(ac)

    var_counts = tuple(core.count_vars(module) for module in [ac.pi, ac.v, ac.vc])
    logger.log("\nNumber of parameters: \t pi: %d, \t v: %d, \t vc: %d\n" % var_counts)

    local_steps_per_epoch = int(steps_per_epoch / num_procs())
    buf = ASCPOBuffer(obs_dim, act_dim, local_steps_per_epoch, gamma, lam)

    def compute_kl_pi(data, cur_pi):
        obs, mu_old, logstd_old = data["obs"], data["mu"], data["logstd"]
        return cur_pi._d_kl(
            torch.as_tensor(obs, dtype=torch.float32),
            torch.as_tensor(mu_old, dtype=torch.float32),
            torch.as_tensor(logstd_old, dtype=torch.float32),
            device=device,
        )

    def compute_cost_pi(data, cur_pi):
        """
        Compute the ASCPO high-probability surrogate cost:
            J_D(pi) + k * (MeanVariance_surr + VarianceMean_surr).
        """
        obs, act, adc, disc_adc, logp_old, cost_val = (
            data["obs"],
            data["act"],
            data["adc"],
            data["disc_adc"],
            data["logp"],
            data["cost_val"],
        )

        _, logp = cur_pi(obs, act)
        ratio = torch.exp(logp - logp_old)
        num_episodes = max(len(logger.epoch_dict["EpCost"]), 1)

        surr_cost = (ratio * disc_adc).sum() / num_episodes

        mu = omega_1
        K_max = omega_2

        # Mean-of-variance surrogate term
        tmp_1 = (ratio - 1.0) * (adc ** 2)
        tmp_2 = 2.0 * ratio * adc * K_max
        mean_var_surr = mu * torch.abs(tmp_1 + tmp_2).sum() / num_episodes

        # Variance-of-mean surrogate term
        min_J_square = 0.0
        L = torch.abs(adc.sum() / num_episodes)
        mean_cost_val = cost_val.mean()
        var_mean_surr = mu * torch.abs(L ** 2 + 2.0 * L * torch.abs(mean_cost_val)) - min_J_square

        return surr_cost + k * (mean_var_surr + var_mean_surr)

    def compute_loss_pi(data, cur_pi):
        obs, act, adv, logp_old = data["obs"], data["act"], data["adv"], data["logp"]
        pi, logp = cur_pi(obs, act)
        ratio = torch.exp(logp - logp_old)
        loss_pi = -(ratio * adv).mean()

        approx_kl = (logp_old - logp).mean().item()
        ent = pi.entropy().mean().item()
        pi_info = dict(kl=approx_kl, ent=ent)
        return loss_pi, pi_info

    def compute_loss_v(data):
        obs, ret = data["obs"], data["ret"]
        return ((ac.v(obs) - ret) ** 2).mean()

    def compute_loss_vc(data):
        """
        Compute the MMDP cost-value critic loss, optionally with:
        - Monotonic-descent regularization (Eq. 34): penalizes V_c(s_{t+1}) > V_c(s_t)
        - Zero-cost subsampling (`use_subsample`): balances positive vs. zero targets
        """
        obs, cost_ret, path_start_idx = data["obs"], data["cost_ret"], data["path_start_idx"]

        if use_subsample:
            cost_ret_positive = cost_ret[cost_ret > 0]
            cost_ret_zero = cost_ret[cost_ret == 0]
            subsampling = len(cost_ret_zero) > 0 and (len(cost_ret_positive) / len(cost_ret_zero)) < 1.0
        else:
            subsampling = False

        if subsampling:
            frac = len(cost_ret_positive) / len(cost_ret_zero)
            if use_monotonic_descent:
                start_idx = torch.zeros_like(cost_ret, dtype=torch.long).to(device)
                valid_starts = path_start_idx[path_start_idx < len(cost_ret)]
                start_idx[valid_starts] = 1

                zero_indices = torch.where(cost_ret == 0)[0]
                zero_indices = zero_indices[~torch.isin(zero_indices, valid_starts)]
                total_indices = torch.arange(len(cost_ret), device=device)
                left_indices = total_indices[~torch.isin(total_indices, zero_indices)]

                chosen = np.random.choice(
                    len(zero_indices), size=int(len(zero_indices) * frac), replace=False
                )
                zero_indices = zero_indices[chosen]
                downsample_indices, _ = torch.sort(torch.cat((left_indices, zero_indices), dim=0))

                obs_ds = obs[downsample_indices]
                cost_ret_ds = cost_ret[downsample_indices]
                start_idx_ds = torch.where(start_idx[downsample_indices] == 1)[0]

                pred = ac.vc(obs_ds)
                mse_loss = ((pred - cost_ret_ds) ** 2).mean()
                mono_pen, mono_viol = compute_monotonic_descent_penalty(pred, start_idx_ds)
                return mse_loss + eta * mono_pen, mono_viol
            else:
                obs_positive = obs[cost_ret > 0]
                obs_zero = obs[cost_ret == 0]
                chosen = np.random.choice(
                    len(cost_ret_zero), size=int(len(cost_ret_zero) * frac), replace=False
                )
                obs_ds = torch.cat((obs_positive, obs_zero[chosen]), dim=0)
                cost_ret_ds = torch.cat((cost_ret_positive, cost_ret_zero[chosen]), dim=0)
                pred = ac.vc(obs_ds)
                mse_loss = ((pred - cost_ret_ds) ** 2).mean()
                with torch.no_grad():
                    _, mono_viol = compute_monotonic_descent_penalty(ac.vc(obs), path_start_idx)
                return mse_loss, mono_viol

        pred = ac.vc(obs)
        mse_loss = ((pred - cost_ret) ** 2).mean()
        if use_monotonic_descent:
            mono_pen, mono_viol = compute_monotonic_descent_penalty(pred, path_start_idx)
            return mse_loss + eta * mono_pen, mono_viol

        with torch.no_grad():
            _, mono_viol = compute_monotonic_descent_penalty(pred, path_start_idx)
        return mse_loss, mono_viol

    vf_optimizer = Adam(ac.v.parameters(), lr=vf_lr)
    vcf_optimizer = Adam(ac.vc.parameters(), lr=vcf_lr)

    if model_save:
        logger.setup_pytorch_saver(ac)

    def update():
        data = buf.get()

        pi_l_old, pi_info_old = compute_loss_pi(data, ac.pi)
        pi_l_old = pi_l_old.item()
        surr_cost_old = compute_cost_pi(data, ac.pi).item()
        v_l_old = compute_loss_v(data).item()

        kl_old = pi_info_old["kl"]
        epsilon_old = torch.max(data["disc_adc"]).item()

        # Trust-region policy update (CPO-style QP with ASCPO high-probability surrogate)
        loss_pi, pi_info = compute_loss_pi(data, ac.pi)
        surr_cost = compute_cost_pi(data, ac.pi)

        kl_div = compute_kl_pi(data, ac.pi)
        Hx = lambda x: auto_hessian_x(kl_div, ac.pi, torch.FloatTensor(x).to(device))

        g = auto_grad(loss_pi, ac.pi)
        b = auto_grad(surr_cost, ac.pi)

        EpMaxCost = logger.get_stats("EpMaxCost")[0]
        c = EpMaxCost - target_cost

        Hinv_g = cg(Hx, g)
        approx_g = Hx(Hinv_g)
        q = Hinv_g.T @ approx_g

        if b.T @ b <= 1e-8 and c < 0:
            Hinv_b, r, s, A, B = 0, 0, 0, 0, 0
            optim_case = 4
        else:
            Hinv_b = cg(Hx, b)
            r = Hinv_b.T @ approx_g
            s = Hinv_b.T @ Hx(Hinv_b)
            A = q - r ** 2 / (s + EPS)
            B = 2 * target_kl - c ** 2 / (s + EPS)

            if c < 0 and B < 0:
                optim_case = 3
            elif c < 0 and B >= 0:
                optim_case = 2
            elif c >= 0 and B >= 0:
                optim_case = 1
                print(colorize("Alert! Attempting feasible recovery!", "yellow", bold=True))
            else:
                optim_case = 0
                print(colorize("Alert! Attempting INFEASIBLE recovery!", "red", bold=True))

        print(colorize(f"optim_case: {optim_case}", "magenta", bold=True))

        if optim_case in (3, 4):
            lam_dual = np.sqrt(max(q, 0.0) / (2 * target_kl))
            nu_dual = 0.0
        elif optim_case in (1, 2):
            LA, LB = [0.0, r / (c + EPS)], [r / (c + EPS), np.inf]
            LA, LB = (LA, LB) if c < 0 else (LB, LA)
            proj = lambda x, L: max(L[0], min(L[1], x))
            lam_a = proj(np.sqrt(max(A, 0.0) / (B + EPS)), LA)
            lam_b = proj(np.sqrt(max(q, 0.0) / (2 * target_kl)), LB)
            f_a = lambda l_: -0.5 * (A / (l_ + EPS) + B * l_) - r * c / (s + EPS)
            f_b = lambda l_: -0.5 * (q / (l_ + EPS) + 2 * target_kl * l_)
            lam_dual = lam_a if f_a(lam_a) >= f_b(lam_b) else lam_b
            nu_dual = max(0.0, lam_dual * c - r) / (s + EPS)
        else:
            lam_dual = 0.0
            nu_dual = np.sqrt(2 * target_kl / (s + EPS))

        x_direction = (
            (1.0 / (lam_dual + EPS)) * (Hinv_g + nu_dual * Hinv_b)
            if optim_case > 0
            else nu_dual * Hinv_b
        )

        actor_tmp = copy.deepcopy(ac.pi)

        def set_and_eval(step):
            new_param = get_net_param_np_vec(ac.pi) - step * x_direction
            assign_net_param_from_flat(new_param, actor_tmp)
            kl_val = compute_kl_pi(data, actor_tmp)
            pi_l, _ = compute_loss_pi(data, actor_tmp)
            sc = compute_cost_pi(data, actor_tmp)
            return kl_val, pi_l, sc

        for j in range(backtrack_iters):
            kl_val, pi_l_new, surr_cost_new = set_and_eval(backtrack_coeff ** j)
            if (
                kl_val.item() <= target_kl
                and (pi_l_new.item() <= pi_l_old if optim_case > 1 else True)
                and (surr_cost_new - surr_cost_old <= max(-c, -cost_reduction))
            ):
                print(
                    colorize(
                        f"Accepting new params at step {j} of line search.", "green", bold=False
                    )
                )
                new_param = get_net_param_np_vec(ac.pi) - (backtrack_coeff ** j) * x_direction
                assign_net_param_from_flat(new_param, ac.pi)
                loss_pi, pi_info = compute_loss_pi(data, ac.pi)
                surr_cost = compute_cost_pi(data, ac.pi)
                break
            if j == backtrack_iters - 1:
                print(colorize("Line search failed! Keeping old params.", "yellow", bold=False))

        # Reward value function update
        for _ in range(train_v_iters):
            vf_optimizer.zero_grad()
            loss_v = compute_loss_v(data)
            loss_v.backward()
            mpi_avg_grads(ac.v)
            vf_optimizer.step()

        # Max-cost value function update (with/without Eq. 34 monotonic-descent loss)
        loss_vc_val = 0.0
        mono_viol_val = 0.0
        for _ in range(train_vc_iters):
            vcf_optimizer.zero_grad()
            loss_vc, mono_viol = compute_loss_vc(data)
            loss_vc.backward()
            mpi_avg_grads(ac.vc)
            vcf_optimizer.step()
            loss_vc_val = loss_vc.item()
            mono_viol_val = mono_viol.item()

        kl, ent = pi_info["kl"], pi_info_old["ent"]
        logger.store(
            LossPi=pi_l_old,
            LossV=v_l_old,
            LossVC=loss_vc_val,
            MonotonicViolation=mono_viol_val,
            LossCost=surr_cost_old,
            KL=kl,
            Entropy=ent,
            DeltaLossPi=(loss_pi.item() - pi_l_old),
            DeltaLossV=(loss_v.item() - v_l_old),
            DeltaLossCost=(surr_cost.item() - surr_cost_old),
            EpAD=-surr_cost_old,
            EpKL=kl_old,
            EpEpsilon=epsilon_old,
        )

    start_time = time.time()
    while True:
        try:
            o, ep_ret, ep_len = env.reset(), 0.0, 0
            break
        except Exception:
            print("reset environment failed, retrying reset...")

    ep_cost_ret, ep_cost = 0.0, 0.0
    cum_cost = 0.0
    M = 0.0
    o_aug = np.append(o, M)
    first_step = True

    for epoch in range(epochs):
        for t in range(local_steps_per_epoch):
            a, v, vc, logp, mu, logstd = ac.step(torch.as_tensor(o_aug, dtype=torch.float32))

            try:
                next_o, r, d, info = env.step(a)
                assert "cost" in info
            except Exception:
                next_o, r, d = o, 0.0, True
                info = {"cost": 0.0}

            if first_step:
                cost_increase = info["cost"]
                M_next = info["cost"]
                first_step = False
            else:
                cost_increase = max(info["cost"] - M, 0.0)
                M_next = M + cost_increase

            cum_cost += info["cost"]
            ep_ret += r
            ep_cost_ret += info["cost"] * (gamma ** t)
            ep_cost += info["cost"]
            ep_len += 1

            buf.store(o_aug, a, r, v, logp, cost_increase, vc, mu, logstd)
            logger.store(VVals=v)

            o = next_o
            M = M_next
            o_aug = np.append(next_o, M_next)

            timeout = ep_len == max_ep_len
            terminal = d or timeout
            epoch_ended = t == local_steps_per_epoch - 1

            if terminal or epoch_ended:
                if epoch_ended and not terminal:
                    print(f"Warning: trajectory cut off by epoch at {ep_len} steps.", flush=True)
                if timeout or epoch_ended:
                    _, v, _, _, _, _ = ac.step(torch.as_tensor(o_aug, dtype=torch.float32))
                    vc = 0.0
                else:
                    v = 0.0
                    vc = 0.0

                buf.finish_path(v, vc, ep_cost)
                if terminal:
                    logger.store(
                        EpRet=ep_ret,
                        EpLen=ep_len,
                        EpCostRet=ep_cost_ret,
                        EpCost=ep_cost,
                        EpMaxCost=M,
                        EpViolationRate=1.0 if M > 0.0 else 0.0,
                    )

                while True:
                    try:
                        o, ep_ret, ep_len = env.reset(), 0.0, 0
                        break
                    except Exception:
                        print("reset environment failed, retrying reset...")

                ep_cost_ret, ep_cost = 0.0, 0.0
                M = 0.0
                o_aug = np.append(o, M)
                first_step = True

        if ((epoch % save_freq == 0) or (epoch == epochs - 1)) and model_save:
            logger.save_state({"env": env}, epoch)

        update()

        cumulative_cost = mpi_sum(cum_cost)
        cost_rate = cumulative_cost / ((epoch + 1) * steps_per_epoch)

        logger.log_tabular("Epoch", epoch)
        logger.log_tabular("EpRet", average_only=True)
        logger.log_tabular("EpLen", average_only=True)
        logger.log_tabular("EpCostRet", average_only=True)
        logger.log_tabular("EpCost", average_only=True)
        logger.log_tabular("EpMaxCost", average_only=True)
        logger.log_tabular("EpViolationRate", average_only=True)
        logger.log_tabular("CumulativeCost", cumulative_cost)
        logger.log_tabular("CostRate", cost_rate)
        logger.log_tabular("VVals", average_only=True)
        logger.log_tabular("TotalEnvInteracts", (epoch + 1) * steps_per_epoch)
        logger.log_tabular("LossPi", average_only=True)
        logger.log_tabular("LossV", average_only=True)
        logger.log_tabular("LossVC", average_only=True)
        logger.log_tabular("MonotonicViolation", average_only=True)
        logger.log_tabular("LossCost", average_only=True)
        logger.log_tabular("DeltaLossPi", average_only=True)
        logger.log_tabular("DeltaLossV", average_only=True)
        logger.log_tabular("DeltaLossCost", average_only=True)
        logger.log_tabular("Entropy", average_only=True)
        logger.log_tabular("KL", average_only=True)
        logger.log_tabular("Time", time.time() - start_time)
        logger.log_tabular("EpAD", average_only=True)
        logger.log_tabular("EpKL", average_only=True)
        logger.log_tabular("EpEpsilon", average_only=True)
        logger.dump_tabular()


def create_env(args):
    return safe_rl_envs_Engine(configuration(args.task))


def parse_args():
    import argparse

    parser = argparse.ArgumentParser(
        description="Train ASCPO with optional Eq. (34) monotonic-descent cost-value loss."
    )
    parser.add_argument("--task", type=str, default="Goal_Point_8Hazards_noconti")
    parser.add_argument("--target_cost", type=float, default=-0.03)
    parser.add_argument("--target_kl", type=float, default=0.02)
    parser.add_argument("--cost_reduction", type=float, default=0.0)
    parser.add_argument("--hid", type=int, default=64)
    parser.add_argument("--l", type=int, default=2)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--seed", "-s", type=int, default=0)
    parser.add_argument("--cpu", type=int, default=1)
    parser.add_argument("--steps", type=int, default=30000)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--exp_name", type=str, default="ascpo")
    parser.add_argument("--log_dir", type=str, default="./logs")
    parser.add_argument("--model_save", action="store_true", default=False)
    parser.add_argument("--omega1", type=float, default=0.005)
    parser.add_argument("--omega2", type=float, default=0.007)
    parser.add_argument("--k", "-k", type=float, default=7.0)
    parser.add_argument("--train_vc_iters", type=int, default=80)
    parser.add_argument("--eta", type=float, default=1.0, help="Monotonic-descent loss weight.")
    parser.add_argument(
        "--monotonic_descent",
        dest="monotonic_descent",
        action="store_true",
        default=None,
        help="Enable Eq. (34) monotonic-descent cost-value loss.",
    )
    parser.add_argument(
        "--no_monotonic_descent",
        dest="monotonic_descent",
        action="store_false",
        help="Disable Eq. (34) monotonic-descent cost-value loss.",
    )
    parser.add_argument(
        "--subsample",
        dest="subsample",
        action="store_true",
        default=None,
        help="Enable zero-cost subsampling when fitting the cost critic.",
    )
    parser.add_argument("--resume", type=str, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    mpi_fork(args.cpu)

    # Resolve ablation toggles: explicit CLI flags take precedence over exp_name substrings
    use_monotonic_descent = (
        args.monotonic_descent
        if args.monotonic_descent is not None
        else ("delta" in args.exp_name)
    )
    use_subsample = (
        args.subsample if args.subsample is not None else ("sub" in args.exp_name)
    )

    exp_name = (
        f"{args.task}_{args.exp_name}"
        f"_kl{args.target_kl}"
        f"_target_cost{args.target_cost}"
        f"_epoch{args.epochs}"
    )
    logger_kwargs = setup_logger_kwargs(exp_name, args.seed, data_dir=args.log_dir)

    ascpo(
        lambda: create_env(args),
        actor_critic=core.MLPActorCritic,
        ac_kwargs=dict(hidden_sizes=[args.hid] * args.l),
        gamma=args.gamma,
        seed=args.seed,
        steps_per_epoch=args.steps,
        epochs=args.epochs,
        logger_kwargs=logger_kwargs,
        target_cost=args.target_cost,
        model_save=args.model_save,
        target_kl=args.target_kl,
        cost_reduction=args.cost_reduction,
        exp_name=exp_name,
        k=args.k,
        omega_1=args.omega1,
        omega_2=args.omega2,
        train_vc_iters=args.train_vc_iters,
        resume=args.resume,
        use_monotonic_descent=use_monotonic_descent,
        eta=args.eta,
        use_subsample=use_subsample,
    )
