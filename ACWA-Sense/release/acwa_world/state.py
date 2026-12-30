"""Main causal state contract, modality-independent. No access to targets or future frames."""
from dataclasses import dataclass, field, asdict
from typing import Optional, Literal
import math

@dataclass(frozen=True)
class Observation:
    track_id: str
    timestamp_s: Optional[float]
    source_hashes: tuple[str,...]
    modalities: tuple[str,...]
    coordinate_frame: str
    bearing: Optional[tuple[float,float,float]]
    range_m: Optional[float] = None
    range_variance_m2: Optional[float] = None
    kind: Literal['measured','estimated','unknown'] = 'estimated'
    audio_active: Optional[bool] = None
    frame_index: Optional[int] = None
    @property
    def tick(self):
        return self.frame_index if self.frame_index is not None else self.timestamp_s
    @property
    def clock_unit(self):
        return "frame_index" if self.frame_index is not None else "seconds"
    # range is estimated unless directly physically measured; never present inferred range as truth.
    def __post_init__(self):
        if not self.track_id or not self.coordinate_frame or self.tick is None or not math.isfinite(self.tick) or (self.timestamp_s is None)==(self.frame_index is None):raise ValueError('bad observation identity/time/frame')
        if self.frame_index is not None and (not isinstance(self.frame_index,int) or self.frame_index<0):raise ValueError('invalid source frame index')
        if not self.modalities or not self.source_hashes or any(len(x)!=64 for x in self.source_hashes):raise ValueError('missing physical observation provenance')
        if self.bearing is None:
            if self.kind!='unknown' or self.range_m is not None:raise ValueError('missing bearing')
        elif not all(math.isfinite(x) for x in self.bearing) or abs(math.sqrt(sum(x*x for x in self.bearing))-1)>1e-3:raise ValueError('invalid unit bearing')
        if self.kind=='unknown' and self.range_m is not None:raise ValueError('unknown range cannot have metric value')
        if self.range_m is not None and not (math.isfinite(self.range_m) and self.range_m>0):raise ValueError('invalid range')
        if self.range_variance_m2 is not None and not (math.isfinite(self.range_variance_m2) and self.range_variance_m2>=0):raise ValueError('invalid variance')

@dataclass
class Track:
    latest: Observation
    last_seen_s: float
    support: int = 1 # count of causal updates, including unknown; not proof of correct observations
    prior: Optional[Observation] = None
    memory: dict = field(default_factory=dict)
    def current(self,t):
        # Stale state is a historical memory, never a new observation, never expressed as current coordinates.
        a=self.latest;fresh=abs(t-self.last_seen_s)<1e-8;frames=a.clock_unit=='frame_index'
        return dict(track_id=a.track_id, status=('current_'+a.kind) if fresh else 'unobserved',
                    coordinate_frame=a.coordinate_frame, timestamp_s=None if frames else t,last_seen_s=None if frames else self.last_seen_s,
                    **({'frame_index':int(t),'last_update_frame_index':int(self.last_seen_s)} if frames else {}),
                    support=self.support, modalities=a.modalities if fresh else (), 
                    position_m=tuple(x*a.range_m for x in a.bearing) if fresh and a.range_m is not None else None,
                    bearing=a.bearing if fresh else None, range_variance_m2=a.range_variance_m2 if fresh else None,
                    audio_active=a.audio_active if fresh else None,
                    source_hashes=a.source_hashes if fresh else (),
                    historical_observation=asdict(a) if not fresh else None)

@dataclass
class WorldState:
    """One recording, one monotonic state. Coordinate frames explicitly preserved."""
    recording_id: str
    horizon_s: float = 2.
    t: Optional[float] = None
    tracks: dict[str,Track] = field(default_factory=dict)
    clock_unit: Literal['seconds','frame_index']='seconds'
    horizon_frames: Optional[int]=None
    scene_memory: dict=field(default_factory=dict)
    def step(self,t:float,observations:list[Observation],updates:Optional[dict]=None,scene_update:Optional[dict]=None,scene_summary:Optional[dict]=None):
        if not math.isfinite(t) or self.t is not None and t<=self.t:raise ValueError('noncausal timestamps')
        if self.clock_unit not in ('seconds','frame_index') or self.clock_unit=='frame_index' and not isinstance(t,int):raise ValueError('invalid state clock')
        if any(x.clock_unit!=self.clock_unit or abs(x.tick-t)>1e-8 for x in observations):raise ValueError('observation time mismatch')
        if len({o.track_id for o in observations})!=len(observations):raise ValueError('duplicate track update')
        horizon=self.horizon_s if self.clock_unit=='seconds' else self.horizon_frames
        if horizon is None or horizon<0:raise ValueError('explicit clock-matched horizon required')
        self.tracks={i:p for i,p in self.tracks.items() if t-p.last_seen_s<=horizon}
        updates=updates or {}
        if set(updates)-{o.track_id for o in observations}:raise ValueError('memory update without current observation')
        for a in observations:
            p=self.tracks.get(a.track_id)
            self.tracks[a.track_id]=Track(a,t,p.support+1,p.latest,updates.get(a.track_id,{})) if p else Track(a,t,memory=updates.get(a.track_id,{}))
        if scene_update is not None:self.scene_memory.update(scene_update)
        if scene_summary is not None and scene_update is None:raise ValueError('scene summary requires actual update')
        self.t=t
        return dict(recording_id=self.recording_id,timestamp_s=t if self.clock_unit=='seconds' else None,**({'frame_index':t,'clock_unit':self.clock_unit} if self.clock_unit=='frame_index' else {}),tracks=[self.tracks[i].current(t) for i in sorted(self.tracks)],**({'scene':scene_summary} if scene_summary is not None else {}))
