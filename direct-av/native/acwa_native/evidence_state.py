"""Bridge verified source-clock native evidence to the existing ACWA state without inventing geometry."""
import math
from .world_state import WorldState
class NativeWorldSession:
    def __init__(self,snapshot,source_sha256,horizon_s=2.):
        if len(source_sha256)!=64:raise ValueError('recording source SHA-256 required')
        self.source_sha256=source_sha256;self.snapshot=snapshot;self.state=WorldState(source_sha256,horizon_s=horizon_s)
    def step(self,timestamp_s,lookback_s,observations=()):
        if not math.isfinite(timestamp_s) or not math.isfinite(lookback_s) or lookback_s<=0:raise ValueError('invalid source-clock step')
        # No inference of tracks or geometry based on mere embeddings. Real measured/estimated track observations can be supplied by the caller.
        for a in observations:
            if self.source_sha256 not in a.source_hashes:raise ValueError('observation is not linked to this source; explicit sensor alignment required')
        selected=self.snapshot.query(self.source_sha256,timestamp_s-lookback_s,timestamp_s+1e-9,timestamp_s)
        streams=[dict(stream_id=x.stream.stream_id,encoder_id=x.stream.encoder_id,modality=x.stream.modality,tensor=x.stream.tensor_key,exact_rows=len(x.indices),time_mapping=x.stream.time_mapping) for x in selected]
        scene=dict(source_sha256=self.source_sha256,available_native_evidence=streams,metric_geometry='unknown unless provided by explicit calibrated observations',clock='source seconds; availability is context bound, not wall-clock latency')
        return self.state.step(timestamp_s,list(observations),scene_update=scene,scene_summary=scene)
