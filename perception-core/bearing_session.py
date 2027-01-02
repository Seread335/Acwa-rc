"""Calibrated, model-neutral acoustic bearing evidence; no ASR or source identity.

The fixed 48 kHz prototype uses a measured directional impulse response and
recorded sensor rotation. It estimates horizontal acoustic bearing, not range,
speaker activity, position, or semantic understanding.
"""
import argparse
import hashlib
import itertools
import json
import pathlib
import re
import sys
import tempfile

import numpy as np

P = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(P.parent / "direct-av" / "native"))
from acwa_native.store import NativeTokenStore, digest
from acwa_native.index import NativeEvidenceIndex

SCHEMA = "acwa/bearing-session/1"
CLOCK = "source-relative microseconds"
ENCODER = "ACWA calibrated phase bearing 48k/1"
RATE, WINDOW, HOP = 48000, 4800, 2400
ANGLES = np.arange(-180., 180., 5.)
RAD = np.deg2rad(ANGLES)
GRID = np.stack([np.sin(RAD), np.zeros(len(RAD)), np.cos(RAD)], axis=1)
DIST = np.abs((ANGLES[:, None] - ANGLES[None, :] + 180) % 360 - 180)
BINS = np.arange(300, 3500, 60) // 10
HANN = np.hanning(WINDOW)


def unknown(reason):
    return {"status": "unknown", "reason": reason}


def array_sha(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def require_sha(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("SHA-256 identity required")
    return value


def unit(z):
    return z / np.maximum(np.abs(z), 1e-20)


def integer_array(x, name):
    x = np.asarray(x)
    if x.ndim != 1 or x.dtype.kind not in "iu":
        raise ValueError(name + " must be an integer vector")
    return x.astype(np.int64)


def validate_calibration(ir, directions, mic_channels, calibration_channels, channels):
    ir = np.asarray(ir)
    dirs = np.asarray(directions, dtype=np.float64)
    mc = integer_array(mic_channels, "mic_channels")
    cc = integer_array(calibration_channels, "calibration_channels")
    if (ir.ndim != 3 or ir.dtype.kind != "f" or ir.shape[0] < 2
            or ir.shape[0] > WINDOW or ir.shape[1] < 4 or not np.isfinite(ir).all()):
        raise ValueError("measured real IR must be [samples,directions,channels], <= 4800 samples")
    if dirs.shape != (ir.shape[1], 3) or not np.isfinite(dirs).all() or not np.allclose(
            np.linalg.norm(dirs, axis=1), 1, rtol=0, atol=1e-7):
        raise ValueError("measured unit directions in local frame required")
    if len(mc) != 4 or len(cc) != 4 or len(set(mc)) != 4 or len(set(cc)) != 4:
        raise ValueError("validated prototype requires exactly four distinct corresponding microphones")
    if (mc < 0).any() or (mc >= channels).any() or (cc < 0).any() or (cc >= ir.shape[2]).any():
        raise ValueError("invalid channel correspondence")
    return ir, dirs, mc, cc


def validate_pose(centers, rotations, availability, sample_count):
    centers = integer_array(centers, "center_sample")
    availability = integer_array(availability, "pose_available_sample")
    rotations = np.asarray(rotations, dtype=np.float64)
    if (not len(centers) or len(centers) != len(availability)
            or rotations.shape != (len(centers), 3, 3) or not np.isfinite(rotations).all()):
        raise ValueError("one measured rotation and availability per center sample required")
    if (np.diff(centers) <= 0).any() or (centers < WINDOW // 2).any() or (
            (centers - WINDOW // 2) % HOP).any() or (centers + WINDOW // 2 > sample_count).any():
        raise ValueError("pose centers must match actual complete window grid")
    if (availability < centers).any():
        raise ValueError("pose cannot be available before its source timestamp")
    if not np.allclose(rotations @ rotations.transpose(0, 2, 1), np.eye(3), rtol=0, atol=1e-7) or not np.allclose(
            np.linalg.det(rotations), 1, rtol=0, atol=1e-7):
        raise ValueError("proper world_from_local rotations required")
    # A pose arriving later than the audio support is allowed; never expose until both are available.
    return centers, rotations, availability


def calculate(pcm, ir, directions, mic_channels, calibration_channels,
              center_sample, world_from_local, pose_available_sample):
    """Run fixed ordinary calibration matching and causal score-map EMA.
    No labels are accepted. Only past 100 ms samples and the supplied center rotation are used.
    """
    from scipy.fft import rfft
    pcm = np.asarray(pcm)
    if pcm.ndim != 2 or pcm.dtype != np.int32 or pcm.shape[0] < WINDOW:
        raise ValueError("native PCM32 [samples,channels] required")
    ir, dirs, mc, cc = validate_calibration(ir, directions, mic_channels, calibration_channels, pcm.shape[1])
    centers, rot, pavail = validate_pose(center_sample, world_from_local, pose_available_sample, len(pcm))
    pairs = np.array(list(itertools.combinations(range(4), 2)))
    h = rfft(ir[:, :, cc], n=WINDOW, axis=0)[BINS]
    steering = unit(h[:, :, pairs[:, 0]] * h[:, :, pairs[:, 1]].conj()).transpose(1, 0, 2).conj()
    maps, nearest, states, margins, prev = [], [], [], [], None
    last = None
    for center, R in zip(centers, rot):
        lo = int(center) - WINDOW // 2
        hi = lo + WINDOW
        local = GRID @ R
        ids = np.argmax(local @ dirs.T, axis=1)
        f = rfft(pcm[lo:hi, mc].astype(np.float64) * HANN[:, None], axis=0)[BINS]
        obs = unit(f[:, pairs[:, 0]] * f[:, pairs[:, 1]].conj())
        # Retain the same phase-map reduction and fixed ordinary EMA used in the physical evaluation.
        score = np.real(steering[ids] * obs[None, :, :]).mean(axis=(1, 2))
        norm = (score - score.mean()) / max(float(score.std()), 1e-12)
        # Gaps in measured pose support must not carry a stale track.
        if prev is None or center - last != HOP:
            prev = norm.copy()
        else:
            prev = .35 * norm + .65 * prev
        raw_index = int(np.argmax(norm))
        index = int(np.argmax(prev))
        margins.append(float(norm[raw_index] - norm[DIST[raw_index] >= 30].max()))
        states.append([ANGLES[raw_index], ANGLES[index]])
        maps.append(score)
        nearest.append(ids)
        last = center
    support = np.stack([centers - WINDOW // 2, centers + WINDOW // 2], axis=1)
    available = np.maximum(support[:, 1], pavail)
    state_support = support.copy()
    # EMA state depends on prior observations; delayed previous pose can delay later state too.
    for i in range(1, len(available)):
        if centers[i] - centers[i-1] == HOP:
            available[i] = max(available[i], available[i-1])
            state_support[i, 0] = state_support[i-1, 0]
    return dict(pcm=pcm, center_sample=centers, support_sample=support,
                available_sample=available, state_support_sample=state_support, pose_available_sample=pavail, world_from_local=rot,
                measured_directions=dirs, mic_channels=mc, calibration_channels=cc,
                raw_score_map=np.asarray(maps), nearest_direction=np.asarray(nearest),
                estimates_deg=np.asarray(states), margin=np.asarray(margins), angles_deg=ANGLES.copy())


def ingest(wav_path, calibration_path, pose_path, root, *, frame):
    """Input NPZs are user-provided calibration and timestamped measured rotation, not model weights."""
    from scipy.io import wavfile
    if not isinstance(frame, str) or not frame.strip():
        raise ValueError("explicit nonempty world coordinate frame required")
    wav_path, calibration_path, pose_path, root = map(pathlib.Path, (wav_path, calibration_path, pose_path, root))
    hashes = [digest(p) for p in (wav_path, calibration_path, pose_path)]
    import wave
    with wave.open(str(wav_path), "rb") as header:
        if header.getsampwidth() != 4 or header.getcomptype() != "NONE":
            raise ValueError("native uncompressed four-byte PCM WAV required")
        wav_spec = (header.getframerate(), header.getnchannels(), header.getnframes())
    sr, pcm = wavfile.read(wav_path, mmap=True)
    if sr != RATE or pcm.ndim != 2 or wav_spec != (sr, pcm.shape[1], pcm.shape[0]):
        raise ValueError("validated prototype supports only native 48000 Hz multichannel PCM")
    with np.load(calibration_path, allow_pickle=False) as c, np.load(pose_path, allow_pickle=False) as p:
        if int(c["sample_rate"].item()) != RATE:
            raise ValueError("calibration sample rate must be 48000 Hz")
        origin_cal = require_sha(str(c["origin_sha256"].item()))
        origin_pose = require_sha(str(p["origin_sha256"].item()))
        arrays = calculate(pcm, c["ir"], c["directions"], c["mic_channels"], c["calibration_channels"],
                           p["center_sample"], p["world_from_local"], p["pose_available_sample"])
    if [digest(p) for p in (wav_path, calibration_path, pose_path)] != hashes:
        raise ValueError("input changed during ingest")
    meta = dict(source_sha256=hashes[0], encoder_id=ENCODER, frame=frame, clock=CLOCK,
                sample_rate=RATE, sample_count=len(pcm), channel_count=pcm.shape[1],
                duration_us=(len(pcm)*1000000 + RATE-1)//RATE, pcm_sha256=array_sha(pcm),
                calibration_package_sha256=hashes[1], pose_package_sha256=hashes[2],
                calibration_origin_sha256=origin_cal, pose_origin_sha256=origin_pose,
                origin_note="Origin identities are caller-supplied; package bytes verified at ingest.",
                method="measured phase response; fixed score-map EMA 0.35; horizontal bearing only")
    root.mkdir(exist_ok=False, parents=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        NativeTokenStore(tmp).write(arrays, meta)
        ix = NativeEvidenceIndex(root / "evidence")
        key = ix.register(tmp, modality="audio", tensor_key="raw_score_map",
                          native_dtype="float64 phase correlation score",
                          spans=arrays["support_sample"]/RATE,
                          available_after_s=float(arrays["available_sample"].max()/RATE),
                          per_row_available_after=arrays["available_sample"]/RATE,
                          time_mapping="exact native samples; source window and pose availability; fixed causal score EMA",
                          copy=True)
    manifest = dict(schema=SCHEMA, source_sha=hashes[0], frame=frame, clock=CLOCK, stream=key,
                    duration_us=meta["duration_us"], index_sha=digest(root/"evidence/index.json"))
    (root/"bearing-session.json").write_text(json.dumps(manifest, indent=2))
    return manifest


class BearingSession:
    """Read-only verified snapshot. No SciPy, HDF5, or model weights needed to read."""
    def __init__(self, root):
        self.root = pathlib.Path(root)
        m = json.loads((self.root/"bearing-session.json").read_text())
        self.manifest = m
        if (m["schema"] != SCHEMA or m["clock"] != CLOCK or not m["frame"]
                or digest(self.root/"evidence/index.json") != m["index_sha"]):
            raise ValueError("invalid bearing manifest")
        ix = NativeEvidenceIndex(self.root/"evidence")
        if set(ix.entries) != {m["stream"]}:
            raise ValueError("invalid bearing stream set")
        require_sha(m["stream"])
        require_sha(m["source_sha"])
        entry = ix.entries[m["stream"]]
        relative = pathlib.Path(entry["provenance_path"])
        expected = pathlib.Path("stores") / require_sha(entry["manifest_sha256"])
        if relative != expected:
            raise ValueError("nonlocal bearing provenance path")
        base = self.root / "evidence"
        for candidate in (base, base/"stores", base/relative, base/"maps"):
            if candidate.is_symlink():
                raise ValueError("symlink bearing cache path")
        if (entry["modality"] != "audio" or entry["tensor_key"] != "raw_score_map"
                or entry["encoder_id"] != ENCODER or entry["source_sha256"] != m["source_sha"]):
            raise ValueError("bearing source/type mismatch")
        self.arrays, self.metadata = ix.exact_bundle(m["stream"])
        md = self.metadata
        if (md["frame"], md["clock"], md["duration_us"], md["sample_rate"]) != (
                m["frame"], CLOCK, m["duration_us"], RATE):
            raise ValueError("bearing time/coordinate domain mismatch")
        a = self.arrays
        n = len(a["center_sample"])
        if (a["raw_score_map"].shape != (n, len(ANGLES)) or a["estimates_deg"].shape != (n, 2)
                or a["support_sample"].shape != (n, 2) or a["state_support_sample"].shape != (n, 2) or a["available_sample"].shape != (n,)
                or a["pcm"].shape != (md["sample_count"], md["channel_count"])
                or a["pcm"].dtype != np.int32):
            raise ValueError("invalid bearing array contract")

    def _select(self, at, asof, frame, clock):
        if type(at) != int or type(asof) != int:
            raise ValueError("integer source microseconds required")
        if clock != CLOCK or frame != self.manifest["frame"]:
            return None, unknown("domain_mismatch")
        if at < 0 or at >= self.manifest["duration_us"]:
            return None, unknown("outside_recording")
        centers = self.arrays["center_sample"]
        # Select the center's half-open hop interval. Do not substitute an older stale estimate.
        sample = at * RATE // 1000000
        i = int(np.searchsorted(centers, sample, side="right") - 1)
        if i < 0 or sample >= int(centers[i]) + HOP:
            return None, unknown("missing_observation")
        if int(self.arrays["available_sample"][i])*1000000 > asof*RATE:
            return None, unknown("not_yet_observed")
        if float(self.arrays["raw_score_map"][i].std()) <= 1e-12:
            return None, unknown("no_directional_evidence")
        return i, None

    def at(self, at, asof, *, frame, clock=CLOCK):
        i, err = self._select(at, asof, frame, clock)
        if err is not None:
            return err
        a = self.arrays
        lo, hi = map(int, a["support_sample"][i])
        av = int(a["available_sample"][i])
        return dict(status="observed", observation_type="horizontal_acoustic_bearing_estimate",
                    frame=frame, clock=CLOCK, center_sample=int(a["center_sample"][i]),
                    support_sample=[lo, hi], support_us=[lo*1000000//RATE, (hi*1000000+RATE-1)//RATE],
                    available_after_us=(av*1000000+RATE-1)//RATE,
                    ema_state_support_sample=list(map(int, a["state_support_sample"][i])),
                    bearing_deg=float(a["estimates_deg"][i, 1]), raw_bearing_deg=float(a["estimates_deg"][i, 0]),
                    raw_peak_margin=float(a["margin"][i]),
                    confidence_kind="uncalibrated raw-map margin, not probability",
                    range_status="unknown", speaker_activity_status="unknown", identity_status="unknown")

    def native(self, at, asof, *, frame, clock=CLOCK):
        i, err = self._select(at, asof, frame, clock)
        if err is not None:
            return err
        a = self.arrays
        lo, hi = map(int, a["support_sample"][i])
        # Return exactly this past support, not later PCM or score rows.
        return dict(status="observed", observation=self.at(at, asof, frame=frame, clock=clock),
                    stream_id=self.manifest["stream"], encoder_id=ENCODER,
                    arrays=dict(pcm=a["pcm"][lo:hi], raw_score_map=a["raw_score_map"][i],
                                nearest_direction=a["nearest_direction"][i], angles_deg=a["angles_deg"],
                                world_from_local=a["world_from_local"][i]),
                    metadata=dict(source_sha256=self.manifest["source_sha"], sample_rate=RATE,
                                  calibration_package_sha256=self.metadata["calibration_package_sha256"],
                                  pose_package_sha256=self.metadata["pose_package_sha256"]))

    def inspect(self):
        a = self.arrays
        return dict(source_sha=self.manifest["source_sha"], clock=CLOCK, frame=self.manifest["frame"],
                    records=len(a["center_sample"]), duration_us=self.manifest["duration_us"],
                    sample_rate=RATE, channels=self.metadata["channel_count"],
                    native_bytes=sum(v.nbytes for v in a.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest="cmd", required=True)
    c = cmds.add_parser("ingest")
    c.add_argument("wav"); c.add_argument("calibration"); c.add_argument("pose"); c.add_argument("cache")
    c.add_argument("--frame", required=True)
    c = cmds.add_parser("inspect"); c.add_argument("cache")
    c = cmds.add_parser("query"); c.add_argument("cache"); c.add_argument("at", type=int)
    c.add_argument("asof", type=int); c.add_argument("--frame", required=True)
    args = parser.parse_args()
    if args.cmd == "ingest":
        out = ingest(args.wav, args.calibration, args.pose, args.cache, frame=args.frame)
    elif args.cmd == "inspect":
        out = BearingSession(args.cache).inspect()
    else:
        out = BearingSession(args.cache).at(args.at, args.asof, frame=args.frame)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
