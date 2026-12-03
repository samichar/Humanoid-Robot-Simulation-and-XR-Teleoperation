r"""Raw XR recordings -> versioned robot reference clips + manifest, and one-time split freezing.

Runs the existing simulation/retarget.py pipeline on every recording listed in pipeline.yaml
(calibration, SteamVR->MuJoCo frames, 50 Hz resampling, gap flagging, filtering, whole-body IK,
joint-limit and joint-velocity clamping), then copies the result into data/<version>/ with a
manifest of raw-file hashes, config hash, git commit and per-clip retargeting quality.

    python prepare_dataset.py                  # process all recordings in pipeline.yaml
    python prepare_dataset.py --freeze         # also write data/splits.json (refuses to overwrite)

Output per clip, data/<version>/<id>.npz:  t (N,), qpos (N,36) at 50 Hz  (what the env loads)
Raw files are never modified.
"""
import argparse, hashlib, json, shutil, subprocess, sys
from argparse import Namespace
from pathlib import Path
import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[0] / "simulation"))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=HERE,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def freeze(cfg, cfg_hash, available):
    sp = HERE / cfg["splits_file"]
    if sp.exists():
        sys.exit(f"{sp} is already frozen. Bump dataset_version instead of editing it.")
    s = cfg["splits"]
    for name in ("train", "val", "test_nominal"):
        if not s.get(name):
            sys.exit(f"split '{name}' is empty; every split needs clips before freezing.")
    missing = [c for v in s.values() for c in v if c != "stand" and c not in available]
    if missing:
        sys.exit(f"Splits reference recordings that were not processed: {missing}")
    tr, va, te = set(s["train"]), set(s["val"]), set(s["test_nominal"])
    if tr & va or tr & te or va & te:
        sys.exit("train / val / test_nominal must be disjoint.")
    if "stand" in va | te:
        sys.exit("'stand' is a synthetic clip; keep it in train only.")
    sp.parent.mkdir(parents=True, exist_ok=True)
    sp.write_text(json.dumps(dict(dataset_version=cfg["dataset_version"], config_hash=cfg_hash,
                                  git_commit=git_commit(), splits=s), indent=2))
    print("Froze splits ->", sp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(HERE / "pipeline.yaml"))
    ap.add_argument("--freeze", action="store_true", help="write splits.json once; refuses to overwrite")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    cfg_hash = hashlib.sha256(Path(a.config).read_bytes()).hexdigest()[:12]
    raw_dir = (HERE / cfg["raw_dir"]).resolve()
    if a.freeze and (HERE / cfg["splits_file"]).exists():
        sys.exit(f"{HERE / cfg['splits_file']} is already frozen. Bump dataset_version instead of editing it.")
    out = HERE / cfg["out_dir"] / cfg["dataset_version"]
    out.mkdir(parents=True, exist_ok=True)

    import retarget                                     # simulation/retarget.py
    from config import RESULTS
    manifest, failed = {}, {}
    for rid in cfg["recordings"]:
        raw = raw_dir / f"{rid}.npz"
        print(f"[retarget] {rid}")
        try:
            retarget.main(Namespace(recording=str(raw), mode="kinematic", view=False, no_filter=False))
        except Exception as e:                          # e.g. a recording with no pelvis tracker
            failed[rid] = f"{type(e).__name__}: {e}"; print(f"  FAILED: {failed[rid]}"); continue
        shutil.copy(RESULTS / f"retarget_{rid}.npz", out / f"{rid}.npz")
        rep = json.loads((RESULTS / f"retarget_{rid}.json").read_text())
        meta = json.loads(raw.with_suffix(".json").read_text())
        manifest[rid] = dict(raw_sha256=sha256(raw), label=meta.get("sequence"), operator=meta.get("operator"),
                             frames=rep["frames"], ik_error_mm=rep["ik_error_mm"],
                             joint_limit_hits=rep["joint_limit_hits"],
                             max_joint_speed_rad_s=rep["max_joint_speed_rad_s"])
    (out / "manifest.json").write_text(json.dumps(dict(
        dataset_version=cfg["dataset_version"], config_hash=cfg_hash, git_commit=git_commit(),
        rate_hz=50, content="qpos (N,36): pelvis pos (3), pelvis quat wxyz (4), 29 joints in actuator order",
        produced_by="simulation/retarget.py --mode kinematic", clips=manifest, failed=failed), indent=2))
    print(f"Processed {len(manifest)} recordings -> {out}" + (f"; FAILED: {list(failed)}" if failed else ""))
    print("Check each clip before freezing:  cd ..\\simulation && python retarget.py --recording <raw> --view")
    if a.freeze:
        freeze(cfg, cfg_hash, set(manifest))


if __name__ == "__main__":
    main()
