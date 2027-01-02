# Anonymous directional world memory

This optional source-only component extends the same perception catalog and world query API. It takes **calibrated unit rays plus measured rotations**, rather than interpreting raw video itself. It associates nearby directions and persists a world-oriented bearing for at most 0.5 s after the last observation, compensating camera rotation. No learned ACWA weights, identity recognition, detector, range inference, full 3-D coordinates or semantic predictions are introduced.

## Input contract

Provide a local NPZ with NumPy arrays (no pickled objects):

| Array | Shape / type | Meaning |
|---|---|---|
| frame_id | [N], integer | Increasing source frame number |
| at_us | [N], integer | Increasing source-relative frame timestamps, microseconds |
| frame_available_us | [N], integer | Time raw observations are available, >= frame timestamp |
| world_from_local | [N,3,3], float64 | Measured proper rotations; local column vector to world |
| pose_valid | [N], bool | False when the pose cannot support a bearing |
| pose_available_us | [N], integer | Time the measured rotation becomes available |
| observation_offsets | [N+1], integer | CSR offsets into concatenated observations |
| observation_index | [M], integer | Unique nonnegative ephemeral index within each frame |
| local_ray | [M,3], float64 | Calibrated unit vectors in the local sensor frame |
| fov_angles_deg | [K,2], float64, optional | Measured azimuth, elevation calibration samples |
| fov_pixels | [K,2], float64, optional | Corresponding measured pixels; no guessed visibility |

Both optional FOV arrays must be provided together. Field support means only membership in the measured optical calibration hull, not visibility or object existence. Unknown is returned when no FOV is supplied. Missing or invalid poses and gaps in the measured frame/timestamp grid reset persistence. A new source is a new session. Track IDs are session-local and anonymous, not identities; spatially adjacent rays can be confused. Prediction is stationary **direction**, not a position or velocity. The method uses fixed Hungarian association with a 15-degree threshold, a maximum 500,000 µs age, and never extrapolates beyond measured frame instants. The period is specified by the caller; the measured experiment used 50,000 µs / 20 fps.

The caller explicitly supplies the actual recording SHA-256 and coordinate frame name. The input package hash is verified before and after ingest; the package's source identity is a caller assertion, not automatically verified against a video which the component never opens.

## Ingest, query, bind

Install Python 3.12 with NumPy 2.3.5 and SciPy 1.17.0 (requirements-bearing.txt). Offline query only needs NumPy; it does not load a model, detector or SciPy. Use original caller-provided data:

~~~sh
cd perception-core
python direction_session.py ingest /path/to/measured.npz /path/to/world/catalog/directions \
  --source-sha "$RECORDING_SHA256" --frame room-fixed --period-us 50000
python direction_session.py inspect /path/to/world/catalog/directions
python verify_direction.py /path/to/measured.npz /path/to/world/catalog/directions
python direction_session.py at /path/to/world/catalog/directions 50000 50000 --frame room-fixed
python catalog.py build /path/to/world/catalog --direction directions
python world.py bind /path/to/world --catalog catalog
~~~

World query operation: `direction_tracks`, with exact `source_sha`, `clock` = `source-relative microseconds`, `frame`, integer `at`, integer `asof`. The catalog kind is `direction` and its modality is video-backed geometric evidence; it does not expose a semantic video bridge. A catalog retains distinct source identities and rejects duplicate recordings rather than implicitly merging clocks.

Each track contains separate local/world unit rays, an explicit observed flag, last observed frame, age, optional current observation index and measured field support. Source-frame status observed means a supported frame state is available, **not** that every track was observed in that frame. Delayed earlier input conservatively delays dependent state. Queries at unsupported times, in mismatched domains, before availability, or with invalid pose return unknown. The native API returns only the selected frame's arrays, not future frames. The immutable store preserves numeric observations and rotations exactly and verifies hashes; no raw source video or calibration is distributed here.

## Evaluation boundary

See EVALUATION.md for the frozen real-data result and source-detached integration regression. This is an ordinary geometry and timing capability, an optional reusable part of ACWA, not proof of AGI, identity tracking, visually inferred metric 3-D reconstruction, or improved semantic intelligence.
