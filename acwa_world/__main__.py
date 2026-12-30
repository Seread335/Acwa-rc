import argparse,json
def main():
 p=argparse.ArgumentParser(prog='acwa_world',description='ACWA World research preview: causal metric depth memory');s=p.add_subparsers(dest='command',required=True);a=s.add_parser('arkit',help='process native ARKitScenes sensor archives');a.add_argument('--raw',required=True);a.add_argument('--out',required=True);a.add_argument('--recording-id',required=True);a.add_argument('--limit',type=int);a.add_argument('--schema');a.add_argument('--stride',type=int,default=2);a.add_argument('--seed',type=int,default=11,choices=[11,23,47,71,89]);b=s.add_parser("aria",help="process synchronized native Aria stereo/RGB/audio with supplied estimated pose archive");b.add_argument("--vrs",required=True);b.add_argument("--pose",required=True);b.add_argument("--out",required=True);b.add_argument("--recording-id",default="aria-real");b.add_argument("--limit",type=int);b.add_argument("--stride",type=int,default=5);b.add_argument("--sha256");ar=b.add_mutually_exclusive_group();ar.add_argument("--stream-audio",action="store_true",help="causal bounded native packet reader");ar.add_argument("--stream",action="store_true",help="causal native audio and bounded depth output");b.add_argument("--fast",action="store_true",help="exact verified sample optimization; requires --stream, other inputs use ordinary stream");b.add_argument("--tokens",action="store_true",help="export causal numeric spatial and acoustic evidence; requires --stream");c=s.add_parser("stereo",help="process rectified calibrated stereo pairs with causal learned memory");c.add_argument("--manifest",required=True);c.add_argument("--root",required=True);c.add_argument("--out",required=True);c.add_argument("--seed",type=int,default=11,choices=[11,23,47,71,89]);c.add_argument("--ordinary",action="store_true",help="alias for --mode current");c.add_argument("--mode",choices=["current","fixed","forest","multisite"],default="fixed",help="fixed mean default; learned policies are research candidates");paths=c.add_mutually_exclusive_group();paths.add_argument("--reference",action="store_true",help="use original full-feature ordinary stereo path for reproducibility");paths.add_argument("--stream",action="store_true",help="bounded-memory output for long recordings; output must be new or empty");c.add_argument("--limit",type=int);v=s.add_parser("export-viewer",help="export offline viewer from existing actual Aria and stereo outputs");v.add_argument("--aria",required=True);v.add_argument("--stereo",required=True);v.add_argument("--out",required=True);e=s.add_parser("audio-events",help="experimental native audio annotation onset/activity probabilities, not classes or ASR");input_group=e.add_mutually_exclusive_group(required=True);input_group.add_argument("--features");input_group.add_argument("--wav");e.add_argument("--out",required=True);e.add_argument("--mode",choices=["linear","temporal"],default="linear");e.add_argument("--sha256");e.add_argument("--limit",type=int);e.add_argument("--stream",action="store_true",help="bounded chronological audio token inference");m=s.add_parser("export-cloud",help="export metric estimated 3D from RC11 stereo stream output");m.add_argument("--manifest",required=True);m.add_argument("--root",required=True);m.add_argument("--stereo",required=True);m.add_argument("--out",required=True);m.add_argument("--stride",type=int,default=4);t=s.add_parser("replay-evidence",help="validate and replay actual synchronized numeric evidence");t.add_argument("--input",required=True);t.add_argument("--out",required=True);t.add_argument("--sha256");t.add_argument("--metadata-sha256");args=p.parse_args()
 if args.command=='replay-evidence':
  from .evidence_reader import replay
  print(json.dumps(replay(args.input,args.out,expected_npz_sha256=args.sha256,expected_metadata_sha256=args.metadata_sha256),indent=2))
 if args.command=='arkit':
  from .arkit import run
  print(json.dumps(run(args.raw,args.out,args.recording_id,args.limit,args.schema,args.stride,args.seed),indent=2))
 if args.command=='aria':
  from .aria import run
  print(json.dumps(run(args.vrs,args.pose,args.out,args.recording_id,args.limit,args.stride,args.sha256,args.stream_audio,args.stream,optimization="validated_fast" if args.fast else "none",tokens=args.tokens),indent=2))
 if args.command=='stereo':
  mode="current" if args.ordinary else args.mode
  if args.stream:
   from .stereo_stream import run
   print(json.dumps(run(args.manifest,args.root,args.out,args.seed,mode,args.limit),indent=2))
  elif mode in ("fixed","current") and not args.reference:
   from .stereo_fast import run
   print(json.dumps(run(args.manifest,args.root,args.out,mode,args.limit),indent=2))
  else:
   from .stereo_modes import run
   print(json.dumps(run(args.manifest,args.root,args.out,args.seed,mode,args.limit),indent=2))
 if args.command=='export-viewer':
  from .viewer import export
  print(json.dumps(export(args.aria,args.stereo,args.out),indent=2))
 if args.command=='export-cloud':
  from .pointcloud import export
  print(json.dumps(export(args.manifest,args.root,args.stereo,args.out,args.stride),indent=2))
 if args.command=='audio-events':
  if args.stream:
   from .audio_event_stream import run
  else:
   from .audio_events import run
  print(json.dumps(run(args.out,args.features,args.wav,args.mode,args.sha256,args.limit),indent=2))
if __name__=='__main__':main()
