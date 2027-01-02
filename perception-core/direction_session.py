"""Source-scoped anonymous directional memory, not identity or 3-D position.

Inputs are caller-provided calibrated unit rays, measured world_from_local
rotations, frame timestamps and availability. Fixed angular matching and short
world-direction persistence. No sensor detector or trained weights.
"""
import argparse
import json
import pathlib
import re
import sys
import numpy as np

P = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(P.parent / "direct-av" / "native"))
from acwa_native.store import NativeTokenStore, digest

SCHEMA = "acwa/direction-session/1"
CLOCK = "source-relative microseconds"
ENCODER = "ACWA anonymous world direction persistence/1"
GATE_DEG, HORIZON_US = 15.0, 500000


def require_sha(s):
    if not isinstance(s, str) or not re.fullmatch("[0-9a-f]{64}", s):
        raise ValueError("source SHA-256 identity required")
    return s


def unknown(reason):
    return {"status": "unknown", "reason": reason}


def integer_vector(x, name):
    x = np.asarray(x)
    if x.ndim != 1 or x.dtype.kind not in "iu":
        raise ValueError(name + " must be an integer vector")
    if x.dtype.kind == "u" and (x > np.iinfo(np.int64).max).any():
        raise ValueError("integer overflow: " + name)
    return x.astype(np.int64, copy=False)


def float_array(x, name):
    x = np.asarray(x)
    if x.dtype != np.float64:
        raise ValueError(name + " must be native float64")
    return x


def input_arrays(frame_id, at_us, frame_available_us, world_from_local,
                 pose_valid, pose_available_us, observation_offsets,
                 observation_index, local_ray, fov_angles_deg=None,
                 fov_pixels=None):
    ids = integer_vector(frame_id, "frame_id")
    at = integer_vector(at_us, "at_us")
    fa = integer_vector(frame_available_us, "frame_available_us")
    pa = integer_vector(pose_available_us, "pose_available_us")
    offsets = integer_vector(observation_offsets, "observation_offsets")
    obs_id = integer_vector(observation_index, "observation_index")
    ray = float_array(local_ray, "local_ray")
    rot = float_array(world_from_local, "world_from_local")
    valid = np.asarray(pose_valid)
    n = len(ids)
    if (not n or not all(len(v) == n for v in (at, fa, pa, valid))
            or rot.shape != (n, 3, 3) or valid.shape != (n,) or valid.dtype != bool
            or ids[0] < 0 or at[0] < 0 or (np.diff(ids) <= 0).any()
            or (np.diff(at) <= 0).any() or (fa < at).any() or (pa < at).any()):
        raise ValueError("invalid measured frame or pose timeline")
    R = rot[valid]
    if (not np.isfinite(R).all() or
            not np.allclose(R @ R.transpose(0, 2, 1), np.eye(3), atol=1e-7, rtol=0)
            or not np.allclose(np.linalg.det(R), 1, atol=1e-7, rtol=0)):
        raise ValueError("valid poses must be proper measured rotations")
    if (len(offsets) != n+1 or offsets[0] != 0 or (np.diff(offsets) < 0).any()
            or offsets[-1] != len(obs_id) or ray.shape != (len(obs_id), 3)
            or (obs_id < 0).any() or not np.isfinite(ray).all()
            or not np.allclose(np.linalg.norm(ray, axis=1), 1, atol=1e-7, rtol=0)):
        raise ValueError("invalid calibrated anonymous observations")
    for lo, hi in zip(offsets[:-1], offsets[1:]):
        if len(set(obs_id[lo:hi])) != hi-lo:
            raise ValueError("duplicate anonymous observation index within frame")
    if (fov_angles_deg is None) != (fov_pixels is None):
        raise ValueError("both measured optical angle and pixel grids required")
    angles = np.empty((0, 2), np.float64) if fov_angles_deg is None else float_array(fov_angles_deg, "fov_angles_deg")
    pixels = np.empty((0, 2), np.float64) if fov_pixels is None else float_array(fov_pixels, "fov_pixels")
    if (angles.ndim != 2 or angles.shape[1] != 2 or pixels.shape != angles.shape
            or not np.isfinite(angles).all() or not np.isfinite(pixels).all()
            or (0 < len(angles) < 3)):
        raise ValueError("invalid measured FOV support grid")
    return dict(frame_id=ids, at_us=at, frame_available_us=fa, world_from_local=rot,
                pose_valid=valid, pose_available_us=pa, observation_offsets=offsets,
                observation_index=obs_id, local_ray=ray,
                fov_angles_deg=angles, fov_pixels=pixels)


def angular_distance(a, b):
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b), -1, 1))))


def angles(v):
    return np.rad2deg([np.arctan2(v[0], v[2]), np.arctan2(v[1], np.hypot(v[0], v[2]))])


def calculate(*, period_us, **inputs):
    """Ingest with the fixed 15° / 0.5 s gate; only causal frame/pose inputs."""
    from scipy.optimize import linear_sum_assignment
    from scipy.interpolate import LinearNDInterpolator
    if type(period_us) != int or not 0 < period_us <= HORIZON_US:
        raise ValueError("positive measured frame period in integer microseconds required")
    a = input_arrays(**inputs)
    fov = None
    if len(a["fov_angles_deg"]):
        fov = LinearNDInterpolator(a["fov_angles_deg"], a["fov_pixels"])
    states, out_offsets = [], [0]
    n = len(a["frame_id"])
    available = np.maximum(a["frame_available_us"], a["pose_available_us"])
    state_support = a["at_us"].copy()
    tracks, next_id = {}, 0
    for i, at in enumerate(a["at_us"]):
        continuous = (i > 0 and a["pose_valid"][i-1] and
                      a["frame_id"][i]-a["frame_id"][i-1] == 1 and
                      at-a["at_us"][i-1] == period_us)
        if not continuous or not a["pose_valid"][i]:
            tracks.clear()
        else:
            # Assignment depends on previous state, including its availability.
            available[i] = max(available[i], available[i-1])
            state_support[i] = state_support[i-1]
        if not a["pose_valid"][i]:
            out_offsets.append(len(states))
            continue
        R = a["world_from_local"][i]
        lo, hi = a["observation_offsets"][i:i+2]
        local = a["local_ray"][lo:hi]
        rays = np.array([R @ r for r in local], dtype=np.float64).reshape(-1,3)
        for k in list(tracks):
            if at - tracks[k][0] > HORIZON_US:
                del tracks[k]
        keys = sorted(tracks)
        assigned = {}
        used = set()
        if keys and len(rays):
            cost = np.array([[angular_distance(tracks[k][2], r) for r in rays] for k in keys])
            kr, rr = linear_sum_assignment(np.where(cost <= GATE_DEG, cost, 1e6))
            for ki, j in zip(kr, rr):
                if cost[ki,j] <= GATE_DEG:
                    k = keys[ki]
                    tracks[k] = (at, int(a["frame_id"][i]), rays[j])
                    assigned[k] = int(j); used.add(int(j))
        for j, r in enumerate(rays):
            if j in used:
                continue
            k = next_id; next_id += 1
            tracks[k] = (at, int(a["frame_id"][i]), r)
            assigned[k] = j
        for k in sorted(tracks):
            last, last_id, world = tracks[k]
            local_now = R.T @ world
            j = assigned.get(k, -1)
            # Visibility only within caller's measured angle calibration hull.
            visibility = -1 if fov is None else int(np.isfinite(fov(angles(local_now))).all())
            states.append((k, int(at-last), last_id, j, int(a["observation_index"][lo+j]) if j>=0 else -1,
                           local_now, world, visibility))
        out_offsets.append(len(states))
    a.update(state_offsets=np.asarray(out_offsets, np.int64),
             track_id=np.asarray([x[0] for x in states], np.int64),
             age_us=np.asarray([x[1] for x in states], np.int64),
             last_observed_frame=np.asarray([x[2] for x in states], np.int64),
             observation_row=np.asarray([x[3] for x in states], np.int64),
             track_observation_index=np.asarray([x[4] for x in states], np.int64),
             track_local_ray=np.asarray([x[5] for x in states], np.float64).reshape(-1,3),
             track_world_ray=np.asarray([x[6] for x in states], np.float64).reshape(-1,3),
             field_support=np.asarray([x[7] for x in states], np.int8),
             available_us=available, state_support_start_us=state_support)
    return a


def ingest(package, root, *, source_sha, frame, period_us):
    """Store exact caller NPZ and state arrays. Source identity supplied by caller."""
    require_sha(source_sha)
    if not isinstance(frame, str) or not frame.strip():
        raise ValueError("explicit world frame required")
    package, root = pathlib.Path(package), pathlib.Path(root)
    sha = digest(package)
    with np.load(package, allow_pickle=False) as z:
        a = calculate(period_us=period_us, **{k:z[k] for k in z.files})
    if digest(package) != sha:
        raise ValueError("direction package changed during ingest")
    meta = dict(source_sha256=source_sha, encoder_id=ENCODER, clock=CLOCK,
                frame=frame, period_us=period_us, package_sha256=sha,
                record_count=len(a["frame_id"]),
                origin_note="Source identity caller-supplied; input package hash verified.")
    root.mkdir(parents=True, exist_ok=False)
    NativeTokenStore(root/"native").write(a, meta)
    manifest = dict(schema=SCHEMA, source_sha=source_sha, frame=frame, clock=CLOCK,
                    records=len(a["frame_id"]), native_manifest_sha=digest(root/"native/manifest.json"))
    (root/"direction-session.json").write_text(json.dumps(manifest, indent=2))
    return manifest


class DirectionSession:
    """Read-only source-detached replay; only NumPy is needed for queries."""
    def __init__(self, root):
        root = pathlib.Path(root)
        self.root = root
        m = json.loads((root/"direction-session.json").read_text())
        self.manifest = m
        require_sha(m["source_sha"])
        if (m["schema"] != SCHEMA or m["clock"] != CLOCK or not m["frame"]
                or any(p.is_symlink() for p in (root, root/"direction-session.json",
                    root/"native", root/"native/manifest.json"))
                or digest(root/"native/manifest.json") != m["native_manifest_sha"]):
            raise ValueError("direction manifest mismatch")
        if any(p.is_symlink() for p in (root/"native").iterdir()):
            raise ValueError("symlink direction store")
        a, md, _ = NativeTokenStore(root/"native").load(m["source_sha"], ENCODER)
        if (md["frame"], md["clock"], md["record_count"]) != (m["frame"], CLOCK, m["records"]):
            raise ValueError("direction source/domain mismatch")
        self.arrays, self.metadata = a, md
        n = len(a["frame_id"]); t = len(a["track_id"])
        if (n != m["records"] or n < 1 or a["state_offsets"].shape != (n+1,)
                or a["state_offsets"][0] != 0 or a["state_offsets"][-1] != t
                or (np.diff(a["state_offsets"]) < 0).any()
                or a["observation_offsets"].shape != (n+1,)
                or a["observation_offsets"][-1] != len(a["observation_index"])
                or any(a[k].shape != (t,) for k in ("age_us","last_observed_frame",
                       "observation_row","track_observation_index","field_support"))
                or any(a[k].shape != (t,3) for k in ("track_local_ray","track_world_ray"))
                or any(a[k].shape != (n,) for k in ("at_us","available_us","pose_valid","state_support_start_us"))
                or (np.diff(a["at_us"]) <= 0).any() or (a["available_us"] < a["at_us"]).any()
                or (a["age_us"] < 0).any() or (a["age_us"] > HORIZON_US).any()
                or not np.isin(a["field_support"],[-1,0,1]).all()):
            raise ValueError("direction array contract mismatch")

    def _select(self, at, asof, frame, clock):
        if type(at) != int or type(asof) != int:
            raise ValueError("integer source microseconds required")
        if frame != self.manifest["frame"] or clock != CLOCK:
            return None, unknown("domain_mismatch")
        a = self.arrays
        if at < a["at_us"][0] or at > a["at_us"][-1]:
            return None, unknown("outside_recording")
        i = int(np.searchsorted(a["at_us"], at))
        if i == len(a["at_us"]) or a["at_us"][i] != at:
            return None, unknown("missing_observation")
        if a["available_us"][i] > asof:
            return None, unknown("not_yet_observed")
        if not a["pose_valid"][i]:
            return None, unknown("invalid_pose")
        return i, None

    def at(self, at, asof, *, frame, clock=CLOCK):
        i, err = self._select(at, asof, frame, clock)
        if err is not None:
            return err
        a = self.arrays
        lo, hi = a["state_offsets"][i:i+2]
        tracks = []
        for j in range(lo, hi):
            o = int(a["track_observation_index"][j]); vis = int(a["field_support"][j])
            tracks.append(dict(track_id=int(a["track_id"][j]), observed=o>=0,
                               observation_index=o if o>=0 else None,
                               age_us=int(a["age_us"][j]),
                               last_observed_frame=int(a["last_observed_frame"][j]),
                               local_ray=a["track_local_ray"][j].tolist(),
                               world_ray=a["track_world_ray"][j].tolist(),
                               field_support=None if vis<0 else bool(vis)))
        return dict(status="observed", frame_id=int(a["frame_id"][i]), at_us=at,
                    available_us=int(a["available_us"][i]),
                    state_support_start_us=int(a["state_support_start_us"][i]),
                    tracks=tracks, interpretation="anonymous directions only; per-track observed flag distinguishes persistence")

    def native(self, at, asof, *, frame, clock=CLOCK):
        i, err = self._select(at, asof, frame, clock)
        if err is not None:
            return err
        a = self.arrays; lo, hi = a["state_offsets"][i:i+2]
        ol, oh = a["observation_offsets"][i:i+2]
        vals = {k:a[k][lo:hi].copy() for k in ("track_id","age_us","last_observed_frame","observation_row",
                        "track_observation_index","track_local_ray","track_world_ray","field_support")}
        vals.update(local_ray=a["local_ray"][ol:oh].copy(), observation_index=a["observation_index"][ol:oh].copy(),
                    world_from_local=a["world_from_local"][i].copy(),
                    frame_id=a["frame_id"][i:i+1].copy(), at_us=a["at_us"][i:i+1].copy(),
                    available_us=a["available_us"][i:i+1].copy())
        for x in vals.values():
            x.flags.writeable = False
        return dict(status="observed", observation=self.at(at,asof,frame=frame,clock=clock),
                    stream_id=self.manifest["native_manifest_sha"], encoder_id=ENCODER,
                    metadata=dict(self.metadata), arrays=vals)

    def inspect(self):
        return dict(source_sha=self.manifest["source_sha"], frame=self.manifest["frame"],
                    clock=CLOCK, records=self.manifest["records"],
                    observation_count=len(self.arrays["observation_index"]),
                    track_rows=len(self.arrays["track_id"]),
                    measured_field_support=bool(len(self.arrays["fov_angles_deg"])),
                    learned_parameters=0)


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest="command",required=True)
    x=sub.add_parser("ingest"); x.add_argument("package");x.add_argument("root")
    x.add_argument("--source-sha",required=True);x.add_argument("--frame",required=True);x.add_argument("--period-us",required=True,type=int)
    x=sub.add_parser("inspect");x.add_argument("root")
    x=sub.add_parser("at");x.add_argument("root");x.add_argument("at",type=int);x.add_argument("asof",type=int);x.add_argument("--frame",required=True)
    a=p.parse_args()
    if a.command=="ingest":r=ingest(a.package,a.root,source_sha=a.source_sha,frame=a.frame,period_us=a.period_us)
    elif a.command=="inspect":r=DirectionSession(a.root).inspect()
    else:r=DirectionSession(a.root).at(a.at,a.asof,frame=a.frame)
    print(json.dumps(r,indent=2))
if __name__=="__main__":
    main()
