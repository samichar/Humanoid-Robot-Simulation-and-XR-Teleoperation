r"""Gymnasium environment: the G1 imitates retargeted XR motion clips while staying balanced.

Reference clips are the outputs of simulation/retarget.py (results/retarget_<id>.npz,
key "qpos", 50 Hz). The built-in clip name "stand" is the G1 stand keyframe held for 10 s.

Control loop (one env.step = one 50 Hz control step = 10 physics steps at 500 Hz):
    obs_k  -> policy -> a_k in [-1, 1]^29
    ctrl   = q_cmd[k+1] + action_scale * a_k      (action_mode="residual", default)
           = q_stand    + action_scale * a_k      (action_mode="absolute", for the ablation)
    MuJoCo position servos (kp=500) turn ctrl into torque; ctrl is clipped to ctrlrange.

q_ref is the TRUE reference (used for reward and metrics). q_cmd is what the policy is
COMMANDED, i.e. the reference after input perturbations (noise, delay, tracking gaps).
With no perturbations, q_cmd == q_ref.

Observation (float32), in this order:
    joint pos - stand pose (29), joint vel * 0.05 (29), pelvis angular vel, local (3) * 0.25,
    gravity in pelvis frame (3), pelvis linear vel, local (3) * 0.5, pelvis height (1),
    previous action (29),
    for each o in ref_offsets: q_cmd[k+o] - q (29), ref pelvis height - z (1), ref gravity in pelvis frame (3)

Reward (each term in [0, 1] except the smoothness penalty):
    0.45 * exp(-2   * sum (q - q_ref)^2)              joint pose
    0.10 * exp(-0.01* sum (dq - dq_ref)^2)            joint velocity
    0.25 * exp(-40  * sum |p_kp - p_kp_ref|^2)        keypoints (feet, wrists, torso) in pelvis frame
    0.20 * exp(-20*(z - z_ref)^2 - 2*ang_err^2)       pelvis height + orientation
    - 0.005 * sum (a_k - a_{k-1})^2                   action smoothness

Termination:
    fell        pelvis z < FALL_Z, or pelvis tilted > FALL_TILT_DEG, or any non-foot body touches the floor
    track_fail  |z - z_ref| > TRACK_FAIL_Z
Truncation: end of clip or max_episode_steps.
"""
import sys
from pathlib import Path
import numpy as np
import mujoco
import gymnasium as gym
from gymnasium import spaces

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "simulation"))
from config import SCENE_XML, KEYFRAME, CONTROL_HZ  # noqa: E402

FOOT_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")
KEYPOINT_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link",
                   "left_wrist_yaw_link", "right_wrist_yaw_link", "torso_link")
FALL_Z = 0.40            # m; stand pelvis height is 0.79
FALL_TILT_DEG = 60.0
TRACK_FAIL_Z = 0.30      # m of pelvis-height error before the episode is called a failure
SUCCESS_JOINT_RMS = 0.15 # rad; episode counts as success if it finishes without falling and under this

# Perturbations. Training uses TRAIN_RANDOMIZATION when randomize=True; evaluation passes one
# of these dicts per test condition (see evaluate.py). Every key is optional.
NOMINAL = {}
TRAIN_RANDOMIZATION = {
    "friction_range": (0.6, 1.2),      # scale on floor sliding friction
    "mass_range": (0.9, 1.1),          # scale on pelvis + torso mass
    "obs_noise_std": 0.01,             # added to every observation entry
    "ref_noise_std": 0.01,             # rad, added to the commanded reference
    "push_interval_s": (4.0, 8.0),     # random pelvis velocity kicks
    "push_vel": 0.3,                   # m/s
}


class G1ImitationEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": CONTROL_HZ}

    def __init__(self, clips, perturb=None, randomize=False, action_mode="residual",
                 action_scale=0.25, ref_offsets=(1,), max_episode_steps=500,
                 random_start=True, render_mode=None):
        """clips: list of retarget .npz paths and/or "stand". perturb: dict (see NOMINAL above)."""
        self.model = mujoco.MjModel.from_xml_path(str(SCENE_XML))
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.nu = m.nu
        self.substeps = int(round(1.0 / (CONTROL_HZ * m.opt.timestep)))
        self.dt = 1.0 / CONTROL_HZ
        key = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_KEY, KEYFRAME)
        mujoco.mj_resetDataKeyframe(m, self.data, key)
        self.q_stand_full = self.data.qpos.copy()
        self.q_stand = self.q_stand_full[7:].copy()
        self.ctrl_lo, self.ctrl_hi = m.actuator_ctrlrange[:, 0].copy(), m.actuator_ctrlrange[:, 1].copy()
        self.torque_limit = m.jnt_actfrcrange[m.actuator_trnid[:, 0], 1].copy()   # N*m, enforced by MuJoCo

        self.floor_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        self.pelvis_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
        self.torso_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        self.foot_ids = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in FOOT_BODIES}
        self.kp_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in KEYPOINT_BODIES]
        self.nominal_friction = m.geom_friction[self.floor_id].copy()
        self.nominal_mass = m.body_mass.copy()

        self.action_mode, self.action_scale = action_mode, action_scale
        self.ref_offsets = tuple(ref_offsets)
        self.max_episode_steps, self.random_start = max_episode_steps, random_start
        self.perturb = dict(TRAIN_RANDOMIZATION if randomize else (perturb or NOMINAL))
        self.render_mode, self._viewer = render_mode, None

        self.clips = [self._load_clip(c) for c in clips]
        self.clip_names = [Path(c).stem if c != "stand" else "stand" for c in clips]
        self.clip_weights = np.array([len(c["q"]) for c in self.clips], float)
        self.clip_weights /= self.clip_weights.sum()

        n_obs = 29 * 3 + 3 + 3 + 3 + 1 + len(self.ref_offsets) * (29 + 1 + 3)
        self.observation_space = spaces.Box(-np.inf, np.inf, (n_obs,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (self.nu,), np.float32)

    # ------------------------------------------------------------------ reference clips
    def _load_clip(self, path):
        m = self.model
        if path == "stand":
            qpos = np.tile(self.q_stand_full, (10 * CONTROL_HZ, 1))
        else:
            qpos = np.load(path)["qpos"].astype(np.float64)
        n = len(qpos)
        qvel = np.zeros((n, m.nv))
        for k in range(1, n):
            mujoco.mj_differentiatePos(m, qvel[k], self.dt, qpos[k - 1], qpos[k])
        qvel[0] = qvel[1] if n > 1 else 0
        # keypoints in the pelvis frame, pelvis height, gravity in the pelvis frame
        d = mujoco.MjData(m)
        kp = np.zeros((n, len(self.kp_ids), 3)); grav = np.zeros((n, 3))
        for k in range(n):
            d.qpos[:] = qpos[k]
            mujoco.mj_kinematics(m, d)
            kp[k], grav[k] = self._pelvis_frame_features(d)
        return {"q": qpos[:, 7:], "dq": qvel[:, 6:], "z": qpos[:, 2], "quat": qpos[:, 3:7],
                "qpos": qpos, "qvel": qvel, "kp": kp, "grav": grav}

    def _pelvis_frame_features(self, d):
        Rp = d.xmat[self.pelvis_id].reshape(3, 3)
        p0 = d.xpos[self.pelvis_id]
        kp = (d.xpos[self.kp_ids] - p0) @ Rp          # rows: Rp^T (x - p0)
        grav = Rp.T @ np.array([0.0, 0.0, -1.0])
        return kp, grav

    # ------------------------------------------------------------------ gym API
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        rng, m, d, P = self.np_random, self.model, self.data, self.perturb
        options = options or {}
        ci = options.get("clip_index", rng.choice(len(self.clips), p=self.clip_weights))
        self.clip = self.clips[ci]; self.clip_name = self.clip_names[ci]
        n = len(self.clip["q"])
        last_start = max(0, n - 2 - max(self.ref_offsets))
        if "start_frame" in options:
            self.k0 = int(options["start_frame"])
        else:
            self.k0 = int(rng.integers(0, last_start + 1)) if self.random_start else 0
        self.k = self.k0
        self.k_end = min(n - 1 - max(self.ref_offsets), self.k0 + self.max_episode_steps)

        # physical randomization / perturbation
        m.geom_friction[self.floor_id] = self.nominal_friction
        m.body_mass[:] = self.nominal_mass
        if "friction_range" in P:
            m.geom_friction[self.floor_id, 0] *= rng.uniform(*P["friction_range"])
        if "friction_scale" in P:
            m.geom_friction[self.floor_id, 0] *= P["friction_scale"]
        if "mass_range" in P or "mass_scale" in P:
            s = rng.uniform(*P["mass_range"]) if "mass_range" in P else P["mass_scale"]
            for b in (self.pelvis_id, self.torso_id):
                m.body_mass[b] = self.nominal_mass[b] * s

        # reference state initialization: start exactly on the reference
        mujoco.mj_resetData(m, d)
        d.qpos[:] = self.clip["qpos"][self.k]
        d.qvel[:] = self.clip["qvel"][self.k]
        mujoco.mj_forward(m, d)

        # input-perturbation state
        self.q_cmd_hold = None; self.gap_left = 0
        self.last_q_cmd_clean = self.clip["q"][self.k]
        self.next_gap = self._draw_interval("gap_interval_s")
        self.next_push = self._draw_interval("push_interval_s")
        self.prev_action = np.zeros(self.nu)
        self.steps = 0
        self.stats = {"joint_sq": 0.0, "kp_err": 0.0, "effort": 0.0, "act_rate": 0.0,
                      "gap_steps": 0, "pushes": 0}
        return self._obs(), {"clip": self.clip_name, "start_frame": self.k0}

    def step(self, action):
        m, d, P, rng = self.model, self.data, self.perturb, self.np_random
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        base = self.q_cmd_next if self.action_mode == "residual" else self.q_stand
        d.ctrl[:] = np.clip(base + self.action_scale * a, self.ctrl_lo, self.ctrl_hi)

        if self.next_push is not None and self.steps * self.dt >= self.next_push:   # push perturbation
            ang = rng.uniform(0, 2 * np.pi)
            d.qvel[0:2] += P["push_vel"] * np.array([np.cos(ang), np.sin(ang)])
            self.stats["pushes"] += 1
            self.next_push = self.steps * self.dt + self._draw_interval("push_interval_s")

        for _ in range(self.substeps):
            mujoco.mj_step(m, d)
        mujoco.mj_kinematics(m, d)
        self.k += 1; self.steps += 1

        # tracking terms vs the TRUE reference
        c, k = self.clip, self.k
        q, dq = d.qpos[7:], d.qvel[6:]
        kp, grav = self._pelvis_frame_features(d)
        e_q = np.sum((q - c["q"][k]) ** 2)
        e_dq = np.sum((dq - c["dq"][k]) ** 2)
        e_kp = np.sum((kp - c["kp"][k]) ** 2)
        e_z = (d.qpos[2] - c["z"][k]) ** 2
        qerr = np.zeros(3); mujoco.mju_subQuat(qerr, d.qpos[3:7], c["quat"][k])
        e_ang = np.sum(qerr ** 2)
        act_rate = np.sum((a - self.prev_action) ** 2)
        reward = (0.45 * np.exp(-2.0 * e_q) + 0.10 * np.exp(-0.01 * e_dq) + 0.25 * np.exp(-40.0 * e_kp)
                  + 0.20 * np.exp(-20.0 * e_z - 2.0 * e_ang) - 0.005 * act_rate)

        fell = self._fell(grav)
        track_fail = abs(d.qpos[2] - c["z"][k]) > TRACK_FAIL_Z
        terminated = bool(fell or track_fail)
        truncated = bool(not terminated and (self.k >= self.k_end))

        torque = d.actuator_force / self.torque_limit         # fraction of the joint torque limit
        s = self.stats
        s["joint_sq"] += e_q / self.nu; s["kp_err"] += np.sqrt(e_kp / len(self.kp_ids))
        s["effort"] += float(np.mean(torque ** 2)); s["act_rate"] += act_rate
        self.prev_action = a

        info = {"clip": self.clip_name, "fell": fell, "track_fail": track_fail}
        if terminated or truncated:
            n = max(self.steps, 1)
            joint_rms = float(np.sqrt(s["joint_sq"] / n))
            info.update({
                "ep_steps": self.steps, "ep_duration_s": self.steps * self.dt,
                "ep_joint_rms_rad": joint_rms, "ep_keypoint_err_m": s["kp_err"] / n,
                "ep_effort": s["effort"] / n, "ep_action_rate": s["act_rate"] / n,
                "ep_gap_steps": s["gap_steps"], "ep_pushes": s["pushes"],
                "is_success": bool(truncated and joint_rms < SUCCESS_JOINT_RMS),
            })
        if self.render_mode == "human":
            self.render()
        return self._obs(), float(reward), terminated, truncated, info

    # ------------------------------------------------------------------ helpers
    def _next_q_cmd(self):
        """Commanded reference for the next frame (k+1): the true reference after input delay,
        tracking gaps (hold last valid) and noise. Called exactly once per control step."""
        P, rng = self.perturb, self.np_random
        j = max(self.k0, self.k + 1 - int(P.get("ref_delay_steps", 0)))
        q = self.clip["q"][min(j, len(self.clip["q"]) - 1)]
        if self.gap_left > 0:
            self.gap_left -= 1; self.stats["gap_steps"] += 1
            if self.gap_left == 0:
                self.q_cmd_hold = None
        elif self.next_gap is not None and self.steps * self.dt >= self.next_gap:
            self.gap_left = int(P["gap_len_s"] * CONTROL_HZ)
            self.q_cmd_hold = self.last_q_cmd_clean.copy()
            self.next_gap = self.steps * self.dt + P["gap_len_s"] + self._draw_interval("gap_interval_s")
        if self.q_cmd_hold is None:
            self.last_q_cmd_clean = q
        else:
            q = self.q_cmd_hold                                # tracking loss: hold last valid
        if P.get("ref_noise_std", 0) > 0:
            q = q + rng.normal(0, P["ref_noise_std"], q.shape)
        return q

    def _draw_interval(self, key):
        if key not in self.perturb:
            return None
        lo, hi = self.perturb[key]
        return float(self.np_random.uniform(lo, hi))

    def _fell(self, grav):
        d = self.data
        if d.qpos[2] < FALL_Z or -grav[2] < np.cos(np.radians(FALL_TILT_DEG)):
            return True
        for i in range(d.ncon):
            g1, g2 = d.contact[i].geom1, d.contact[i].geom2
            if self.floor_id in (g1, g2):
                other = g2 if g1 == self.floor_id else g1
                if self.model.geom_bodyid[other] not in self.foot_ids:
                    return True
        return False

    def _obs(self):
        d, c = self.data, self.clip
        q, dq = d.qpos[7:], d.qvel[6:]
        Rp = d.xmat[self.pelvis_id].reshape(3, 3)
        grav = Rp.T @ np.array([0.0, 0.0, -1.0])
        parts = [q - self.q_stand, 0.05 * dq, 0.25 * d.qvel[3:6], grav,
                 0.5 * (Rp.T @ d.qvel[0:3]), [d.qpos[2]], self.prev_action]
        self.q_cmd_next = self._next_q_cmd()               # also used by the next step()
        for o in self.ref_offsets:
            j = min(self.k + o, len(c["q"]) - 1)
            q_cmd = self.q_cmd_next if o == 1 else c["q"][j]
            parts += [q_cmd - q, [c["z"][j] - d.qpos[2]], c["grav"][j]]
        obs = np.concatenate(parts).astype(np.float32)
        if self.perturb.get("obs_noise_std", 0) > 0:
            obs += self.np_random.normal(0, self.perturb["obs_noise_std"], obs.shape).astype(np.float32)
        return obs

    def render(self):
        if self._viewer is None:
            from mujoco import viewer
            self._viewer = viewer.launch_passive(self.model, self.data)
        self._viewer.sync()

    def close(self):
        if self._viewer is not None:
            self._viewer.close(); self._viewer = None
