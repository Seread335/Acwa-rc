"""Optional reproducible noncommercial research waveform test, no media bundled."""
import argparse,hashlib,json,pathlib,shutil,subprocess,urllib.request,wave
URL='https://data.bris.ac.uk/datasets/3h91syskeag572hl6tvuovwv4d/videos/train/P15/P15_01.MP4'
SIZE=176954255
SHA='1d6a9aee61ff0e6143c67e1532e5944f803bcc25953511f27594d99c949a54b2'
MD5='1fee4c8a49abe2038a5ee8b9bfd82c59'
PCM_SHA='07efbd8bd20d56793684c98d6ff0df622fb6b2845f2a847502fd7c9597a534ae'
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('outdir',type=pathlib.Path);a=p.parse_args()
 if shutil.which('ffmpeg') is None or shutil.which('ffprobe') is None:raise RuntimeError('Install ffmpeg/ffprobe separately for this optional reproduction.')
 root=a.outdir
 if root.exists():raise FileExistsError('choose a new directory')
 root.mkdir(parents=True)
 src=root/'P15_01.MP4';wav=root/'P15_01-actual-24k.wav'
 with urllib.request.urlopen(urllib.request.Request(URL,headers={'Cache-Control':'no-cache','Accept-Encoding':'identity'}),timeout=120) as r,src.open('wb') as f:
  if r.status!=200:raise IOError('publisher download failed')
  while b:=r.read(2**20):f.write(b)
 if src.stat().st_size!=SIZE or hashlib.file_digest(src.open('rb'),'sha256').hexdigest()!=SHA or hashlib.file_digest(src.open('rb'),'md5').hexdigest()!=MD5:
  raise ValueError('publisher source hash mismatch, do not decode')
 info=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','a:0','-show_entries','stream=codec_name,sample_rate,channels,channel_layout,start_time,duration','-of','json',str(src)],text=True))
 subprocess.run(['ffmpeg','-nostdin','-v','error','-i',str(src),'-map','0:a:0','-vn','-ac','2','-ar','24000','-c:a','pcm_s16le','-f','wav',str(wav)],check=True)
 with wave.open(str(wav),'rb') as w:
  n=w.getnframes();b=w.readframes(n);h=hashlib.sha256(b).hexdigest()
 report=dict(original_url=URL,source_sha256=SHA,source_md5=MD5,source_bytes=SIZE,original_audio=info,samples_per_channel=n,decoded_pcm_sha256=h,exact_prior=(h==PCM_SHA and n==1125376),source_license='Non-Commercial Government Licence for public sector information, dataset DOI https://doi.org/10.5523/bris.3h91syskeag572hl6tvuovwv4d; actual training sample, no commercial use; converted actual 48k stereo source to model input 24k PCM')
 (root/'decode-manifest.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
 if not report['exact_prior']:raise ValueError('decoder output differs from earlier exact PCM; do not claim prior numeric parity')
if __name__=='__main__':main()
