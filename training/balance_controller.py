r"""Model-based balance controller (no learning): the alternative to the PPO policy.

It produces the same output as the policy: a correction added to the retargeted joint targets
    motor target = q_cmd[k+1] + action_scale * a
so it drops into G1ImitationEnv, evaluate.py and play.py unchanged.

Every 20 ms it does three things:
  1. Support planning: choose where the center of mass (CoM) should be. A reference foot counts as
     lifted when it is more than lift_height above the other foot. Both feet planted ->
     midpoint of the two foot centers (35 mm ahead of the ankles: the G1 foot extends 50 mm behind
     and 120 mm in front of the ankle). One reference foot lifting now or within `lookahead_s` -> over the
     other (stance) foot, so the weight shifts BEFORE the leg lifts.
  2. CoM feedback ("ankle/hip strategy"): desired CoM velocity = -(kp_com * error + kd_com * CoM velocity),
     horizontal only, measured relative to the support foot.
  3. Uprightness feedback: desired pelvis angular velocity = -(kp_ori * tilt error vs the reference + kd_ori * tilt rate).
Both are mapped to joint-correction rates through the CoM and pelvis Jacobians relative to the support foot
(the planted foot is treated as the fixed point, so rotations of the whole body about the foot are included),
solved by damped least squares over the leg and waist joints only (arms keep following the operator).
In double support a high-weight task keeps the two feet fixed relative to each other (both are on the floor).
The rates are integrated at 50 Hz with a leak back to zero and limited to +-action_scale.

Ablations: use_com=False, use_ori=False, lookahead_s=0 switch off each part.

    from balance_controller import BalanceController
    ctrl = BalanceController(env)        # env = G1ImitationEnv (or a wrapper around it)
    obs, _ = env.reset(); ctrl.reset()
    obs, r, term, trunc, info = env.step(ctrl(obs))
"""
import numpy as np
import mujoco

LEG_WAIST = [f"{s}_{j}_joint" for s in ("left", "right")
             for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")] + \
            ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
# G1 foot contact points are 50 mm behind to 120 mm in front of the ankle (Menagerie model), so the
# center of each foot's support area is 35 mm ahead of the ankle, in the foot frame.
FOOT_CENTER = np.array([0.035, 0.0, 0.0])


class BalanceController:
    def __init__(self, env, kp_com=0.3, kd_com=0.05, kp_ori=0.5, kd_ori=0.05, leak=1.0, feet_weight=10.0,
                 damping=0.02, lift_height=0.03, lookahead_s=0.6, use_com=False, use_ori=False,
                 use_ff=True, ff_iters=3, max_correction=0.5, flat_feet=True, waist_weight=0.3):
        self.env = env.unwrapped
        m = self.env.model
        self.p = dict(kp_com=kp_com, kd_com=kd_com, kp_ori=kp_ori, kd_ori=kd_ori, leak=leak, feet_weight=feet_weight,
                      damping=damping, lift_height=lift_height, use_com=use_com, use_ori=use_ori,
                      use_ff=use_ff, ff_iters=ff_iters, flat_feet=flat_feet, waist_weight=waist_weight)
        # The controller sets the correction range of its own env (the policy's is fixed at 0.25 rad).
        self.env.action_scale = float(max_correction)
        self.dt = 1.0 / self.env.metadata["render_fps"]
        self.lookahead = int(round(lookahead_s * self.env.metadata["render_fps"]))
        self.feet = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in FEET]
        self.pelvis = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        # actuator i drives joint dof act_dof[i]; balance uses only leg + waist actuators
        act_dof = m.jnt_dofadr[m.actuator_trnid[:, 0]]
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in m.actuator_trnid[:, 0]]
        self.bal_act = np.array([i for i, n in enumerate(names) if n in LEG_WAIST])
        self.bal_dof = act_dof[self.bal_act]
        self.is_waist = np.array([names[i].startswith("waist") for i in self.bal_act])
        self.Jc = np.zeros((3, m.nv)); self.Jf = np.zeros((3, m.nv)); self.Jr = np.zeros((3, m.nv))
        self.Jfr = np.zeros((3, m.nv))
        self.reset()

    def reset(self):
        """Call right after env.reset(). Starts the robot in the balanced version of the reference pose
        (the env places it on the raw reference), so the first step does not jolt it."""
        self.corr = np.zeros(len(self.bal_act))
        e = self.env
        if getattr(e, "clip", None) is None:
            return
        self._prepare_clip()
        if self.p["use_ff"]:
            e.data.qpos[7 + self.bal_act] += e.clip["balance_ff"][e.k]
            e.data.qpos[3:7] = e.clip["balance_root"][e.k][3:7]   # pelvis orientation that keeps the feet flat
        # put the lowest supporting foot exactly on the floor (retargeted starts can float or sink)
        mujoco.mj_kinematics(e.model, e.data)
        w = self._support_weights()
        foot_z = e.data.xpos[self.feet, 2]
        planted = self._stand_foot_z()
        sup = [i for i in range(2) if w[i] > 0]
        e.data.qpos[2] -= min(foot_z[i] - planted[i] for i in sup)
        e.data.qvel[:] = 0.0
        mujoco.mj_forward(e.model, e.data)

    def _stand_foot_z(self):
        m = self.env.model; d = mujoco.MjData(m)
        d.qpos[:] = self.env.q_stand_full
        mujoco.mj_kinematics(m, d)
        return d.xpos[self.feet, 2].copy()

    def _prepare_clip(self):
        e = self.env
        if "foot_z" not in e.clip:                     # reference foot heights, computed once per clip
            e.clip["foot_z"] = _ref_foot_heights(e.model, e.clip["qpos"], self.feet)
        if self.p["use_ff"] and "balance_ff" not in e.clip:  # feedforward, computed once per clip
            e.clip["balance_ff"] = self.feedforward(e.clip)

    # -------------------------------------------------------------- support planning
    def _support_weights(self, k=None, clip=None):
        """Weight of each foot as support (sums to 1), from the reference at frame k and lookahead_s ahead."""
        c = clip if clip is not None else self.env.clip
        k = self.env.k if k is None else k
        n = len(c["qpos"])
        lifted = np.zeros(2, bool)
        for j in (k, min(k + self.lookahead, n - 1)):
            z = c["foot_z"][j]                        # a foot is lifted if it is clearly above the OTHER foot
            lifted |= (z - z[::-1]) > self.p["lift_height"]   # (robust to the whole reference floating or sinking)
        if lifted.all() or not lifted.any():
            return np.array([0.5, 0.5])
        return np.where(lifted, 0.0, 1.0)

    # -------------------------------------------------------------- feedforward (balance-aware retargeting)
    def feedforward(self, clip):
        """Per-frame leg/waist corrections that make the reference statically balanced, warm-started
        frame to frame. Returns (N, n_balance_joints), limited to +-action_scale."""
        m = self.env.model
        d = mujoco.MjData(m)
        n = len(clip["qpos"])
        out = np.zeros((n, len(self.bal_act)))
        roots = np.zeros((n, 7))
        corr = np.zeros(len(self.bal_act))
        lim = self.env.action_scale
        self.planted_z = self._stand_foot_z()        # ankle height when the foot is flat on the floor
        for k in range(n):
            w = self._support_weights(k, clip)
            iters = 30 if k == 0 else self.p["ff_iters"]          # first frame has no warm start
            corr = _feedforward_frame(self, m, d, clip["qpos"][k], w, corr, iters, 0.05)
            corr = np.clip(corr, -lim, lim)
            out[k] = corr; roots[k] = self._last_root
        clip["balance_root"] = roots
        return out

    # -------------------------------------------------------------- control law
    def __call__(self, obs=None):
        e, P = self.env, self.p
        m, d = e.model, e.data
        self._prepare_clip()
        w = self._support_weights()

        mujoco.mj_comPos(m, d)
        com = d.subtree_com[self.pelvis].copy()
        centers = [d.xpos[f] + d.xmat[f].reshape(3, 3) @ FOOT_CENTER for f in self.feet]
        sup = w[0] * centers[0] + w[1] * centers[1]

        # Jacobians relative to the support foot (base columns dropped: the floating base is not actuated)
        mujoco.mj_jacSubtreeCom(m, d, self.Jc, self.pelvis)
        # The planted foot is the fixed point, not the pelvis: the CoM velocity seen from a foot that
        # stays put is  v_c - v_f - w_f x (c - p_f)  =  (Jc - Jf + skew(c - p_f) Jf_rot) qdot
        J_com_rel = np.zeros((3, m.nv)); Jfr = np.zeros((3, m.nv))
        for wi, b in zip(w, self.feet):
            if wi > 0:
                mujoco.mj_jacBody(m, d, self.Jf, self.Jfr, b)
                J_com_rel += wi * (self.Jc - self.Jf + _skew(com - d.xpos[b]) @ self.Jfr)
                Jfr += wi * self.Jfr
        mujoco.mj_jacBody(m, d, self.Jf, self.Jr, self.pelvis)
        cols = self.bal_dof
        rows, targets = [], []
        if w.min() > 0:      # double support: the feet must not move relative to each other (they are on the floor)
            JL, JLr, JR, JRr = (np.zeros((3, m.nv)) for _ in range(4))
            mujoco.mj_jacBody(m, d, JL, JLr, self.feet[0]); mujoco.mj_jacBody(m, d, JR, JRr, self.feet[1])
            rows.append(P["feet_weight"] * np.vstack([JL - JR, JLr - JRr])[:, cols]); targets.append(np.zeros(6))
        if P["use_com"]:
            J_com = J_com_rel[:2][:, cols]
            err = (com - sup)[:2]
            vel = (J_com_rel @ d.qvel)[:2]
            rows.append(J_com); targets.append(-(P["kp_com"] * err + P["kd_com"] * vel))
        if P["use_ori"]:
            J_ori = (self.Jr - Jfr)[:2][:, cols]        # pelvis roll/pitch relative to the support foot
            qerr = np.zeros(3)
            mujoco.mju_subQuat(qerr, d.qpos[3:7], e.clip["quat"][e.k])   # body-frame rotation error
            Rp = d.xmat[self.pelvis].reshape(3, 3)
            err_w = Rp @ qerr                                             # world frame
            angvel_w = Rp @ d.qvel[3:6]
            rows.append(J_ori); targets.append(-(P["kp_ori"] * err_w[:2] + P["kd_ori"] * angvel_w[:2]))
        if P["use_com"] or P["use_ori"]:
            # targets are desired task VELOCITIES; solve for joint-correction rates, integrate at 50 Hz
            J = np.vstack(rows); v = np.concatenate(targets)
            dq_dot = J.T @ np.linalg.solve(J @ J.T + P["damping"] ** 2 * np.eye(len(v)), v)
            self.corr += self.dt * (dq_dot - P["leak"] * self.corr)
        lim = e.action_scale
        ff = e.clip["balance_ff"][min(e.k + 1, len(e.clip["qpos"]) - 1)] if P["use_ff"] else 0.0
        self.corr = np.clip(self.corr, -lim, lim)
        a = np.zeros(e.nu)
        a[self.bal_act] = np.clip(ff + self.corr, -lim, lim) / lim
        return a.astype(np.float32)


def _feedforward_frame(self_, m, d, qpos, w, corr, iters, damping):
    """Kinematic balance correction for one reference frame. The pelvis is free (floating base) and each
    supporting foot is pinned to its reference pose (flat on the floor), so leg joints move the hips
    over the feet. Solves for leg + waist joint corrections that put the CoM over the support center;
    waist motion is penalized so the legs do most of the work."""
    cols = np.concatenate([np.arange(6), self_.bal_dof])    # floating base + leg/waist joints
    scale = np.ones(len(cols)); scale[6:][self_.is_waist] = self_.p["waist_weight"]
    ia = 7 + self_.bal_act                                    # qpos index of each balance joint
    Jc = np.zeros((3, m.nv)); Jp = np.zeros((3, m.nv)); Jr = np.zeros((3, m.nv))
    d.qpos[:] = qpos
    mujoco.mj_kinematics(m, d)
    foot_pose = [(d.xpos[f].copy(), d.xmat[f].copy()) for f in self_.feet]
    if self_.p["flat_feet"]:                    # support feet flat on the floor: keep reference yaw and x/y only
        flat = []
        for (p0, R0), z0 in zip(foot_pose, self_.planted_z):
            R = R0.reshape(3, 3); yaw = np.arctan2(R[1, 0], R[0, 0])
            Rf = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
            flat.append((np.array([p0[0], p0[1], z0]), Rf.reshape(9)))
        foot_pose = flat
    q = qpos.copy(); q[ia] = qpos[ia] + corr
    for _ in range(iters):
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        centers = [d.xpos[f] + d.xmat[f].reshape(3, 3) @ FOOT_CENTER for f in self_.feet]
        sup = w[0] * centers[0] + w[1] * centers[1]
        mujoco.mj_jacSubtreeCom(m, d, Jc, self_.pelvis)
        rows = [Jc[:2][:, cols]]; err = [-(d.subtree_com[self_.pelvis] - sup)[:2]]
        for wi, f, (p0, R0) in zip(w, self_.feet, foot_pose):
            if wi > 0:                                        # supporting foot: keep its reference pose
                mujoco.mj_jacBody(m, d, Jp, Jr, f)
                rerr = np.zeros(3); qa = np.zeros(4); qb = np.zeros(4)
                mujoco.mju_mat2Quat(qa, np.asarray(R0).reshape(9)); mujoco.mju_mat2Quat(qb, d.xmat[f])
                mujoco.mju_subQuat(rerr, qa, qb)
                rows += [10 * Jp[:, cols], 10 * Jr[:, cols]]
                err += [10 * (p0 - d.xpos[f]), 10 * (d.xmat[f].reshape(3, 3) @ rerr)]
        J = np.vstack(rows) * scale; v = np.concatenate(err)
        dx = scale * (J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(len(v)), v))
        dq = np.zeros(m.nv); dq[cols] = dx
        mujoco.mj_integratePos(m, q, dq, 1.0)
    self_._last_root = q[:7].copy()                         # pelvis pose that goes with this balanced frame
    return q[ia] - qpos[ia]


def _skew(r):
    return np.array([[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]])


def _ref_foot_heights(m, qpos, feet):
    d = mujoco.MjData(m)
    z = np.zeros((len(qpos), 2))
    for k in range(len(qpos)):
        d.qpos[:] = qpos[k]
        mujoco.mj_kinematics(m, d)
        z[k] = d.xpos[feet, 2]
    return z
