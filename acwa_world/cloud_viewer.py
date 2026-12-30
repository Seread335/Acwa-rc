"""Offline point viewer; embeds exact metric coordinates, grayscale and support."""
import base64,json
from pathlib import Path
import numpy as np

HTML=r"""<!doctype html><html lang="vi"><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:"><meta name="viewport" content="width=device-width,initial-scale=1"><title>ACWA World | 3D</title>
<style>*{box-sizing:border-box}body{margin:0;background:#0e1725;color:#e9f0f8;font:15px system-ui,sans-serif}header{padding:15px 20px;border-bottom:1px solid #324259}h1{font-size:20px;margin:0 0 8px}p{margin:5px 0;color:#b7c9dd}#view{display:block;width:100%;height:65vh;touch-action:none;background:radial-gradient(ellipse at center,#25394a,#07111e)}.bar{display:flex;flex-wrap:wrap;align-items:center;gap:12px;padding:12px 18px}button{background:#263b51;color:white;border:1px solid #537190;border-radius:7px;padding:9px 14px}button:hover{background:#3b5975}label{display:flex;gap:6px;align-items:center}.tag{color:#97ddcb;font-weight:bold}small{display:block;padding:5px 20px;color:#91a7c1}</style>
<header><h1>ACWA World · Không gian 3D từ ảnh thật</h1><p class="tag" id="stats"></p><p>Đây là các điểm bề mặt ước lượng bằng stereo, không phải quét LiDAR hay vật thể đã nhận dạng. Đơn vị mét; chỉ ghép các quan sát hiện tại.</p></header>
<canvas id="view"></canvas><div class="bar"><button id="reset">Góc nhìn ban đầu</button><button id="top">Nhìn từ trên</button><button id="camera">Góc camera thật</button><label><input id="repeat" type="checkbox"> Chỉ hiện điểm được thấy ≥2 khung</label><label><input id="support" type="checkbox"> Tô màu theo số khung hỗ trợ</label><label>Kích cỡ điểm <input id="size" type="range" min="1" max="5" value="2"></label><label>Zoom <input id="zoom" type="range" min="0.3" max="4" value="1" step="0.05"></label></div>
<small>Kéo để xoay, Shift + kéo để dịch, cuộn hoặc dùng thanh Zoom. Không cần mạng. Bộ lọc chỉ đổi cách hiển thị, không sửa dữ liệu. Màu xám từ cường độ ảnh trái; màu hỗ trợ chỉ là số khung quan sát, không phải xác suất đúng. Vùng không quan sát không được tô kín. Dữ liệu mẫu ETH3D delivery_area đã dùng trong nghiên cứu (CC BY-NC-SA 4.0).</small>
<script id="payload" type="application/json">PAYLOAD</script>
<script>
const data=JSON.parse(document.getElementById('payload').textContent);
function decode(s,T){const b=atob(s),a=new Uint8Array(b.length);for(let i=0;i<b.length;i++)a[i]=b.charCodeAt(i);return new T(a.buffer)}
const pts=decode(data.xyz,Float32Array),rgb=decode(data.rgb,Uint8Array),sup=decode(data.support,Int32Array),N=sup.length;
document.getElementById('stats').textContent=N.toLocaleString('vi-VN')+' voxel bề mặt · '+data.frames+' cặp ảnh · voxel 5 cm · '+data.revisited.toLocaleString('vi-VN')+' voxel được thấy nhiều lần';
const c=document.getElementById('view'),ctx=c.getContext('2d'),R=data.R,center=data.center;let yaw=0,pitch=0,dx=0,dy=0,drag=null,zoom=1,frame=0,camMode=false;
const p=new Float32Array(pts.length);for(let i=0;i<N;i++){const x=pts[3*i]-center[0],y=pts[3*i+1]-center[1],z=pts[3*i+2]-center[2];for(let j=0;j<3;j++)p[3*i+j]=x*R[j][0]+y*R[j][1]+z*R[j][2]}
const cp0=new Float32Array(pts.length);for(let i=0;i<N;i++){const x=pts[3*i],y=pts[3*i+1],z=pts[3*i+2];for(let j=0;j<3;j++)cp0[3*i+j]=x*R[j][0]+y*R[j][1]+z*R[j][2]+data.T[j]}
const order=new Array(N),sx=new Float32Array(N),sy=new Float32Array(N),sz=new Float32Array(N);for(let i=0;i<N;i++)order[i]=i;
function draw(){frame=0;const w=c.width,h=c.height;ctx.clearRect(0,0,w,h);const co=Math.cos(yaw),si=Math.sin(yaw),cp=Math.cos(pitch),sp=Math.sin(pitch),k=Math.min(w,h)*0.8/data.radius*zoom;for(let i=0;i<N;i++){if(camMode){const z=cp0[3*i+2];sz[i]=z;if(z<=0){sx[i]=-1;sy[i]=-1;continue}const scale=Math.min(w/data.shape[1],h/data.shape[0])*zoom;sx[i]=w/2+dx+(data.K[0][0]*cp0[3*i]/z+data.K[0][2]-data.shape[1]/2)*scale;sy[i]=h/2+dy+(data.K[1][1]*cp0[3*i+1]/z+data.K[1][2]-data.shape[0]/2)*scale;continue}const x=p[3*i],y=p[3*i+1],z=p[3*i+2],u=x*co-z*si,q=x*si+z*co,v=y*cp-q*sp;sz[i]=y*sp+q*cp;sx[i]=w/2+dx+u*k;sy[i]=h/2+dy+v*k}
order.sort((a,b)=>sz[b]-sz[a]);const color=document.getElementById('support').checked,repeat=document.getElementById('repeat').checked,szp=+document.getElementById('size').value*devicePixelRatio;for(const i of order){if(repeat&&sup[i]<2)continue;const x=sx[i],y=sy[i];if(x<0||x>w||y<0||y>h)continue;const v=rgb[3*i];if(color){const a=Math.min(1,(sup[i]-1)/Math.max(1,data.frames-1));ctx.fillStyle='rgb('+Math.round(70+185*a)+','+Math.round(150+85*a)+','+Math.round(220-150*a)+')'}else{ctx.fillStyle='rgb('+v+','+v+','+v+')'}ctx.fillRect(x,y,szp,szp)}}
function schedule(){if(!frame)frame=requestAnimationFrame(draw)}
function resize(){c.width=Math.round(c.clientWidth*devicePixelRatio);c.height=Math.round(c.clientHeight*devicePixelRatio);schedule()}
c.addEventListener('pointerdown',e=>{drag={x:e.clientX,y:e.clientY};c.setPointerCapture(e.pointerId)});c.addEventListener('pointermove',e=>{if(!drag)return;const a=e.clientX-drag.x,b=e.clientY-drag.y;drag={x:e.clientX,y:e.clientY};if(e.shiftKey){dx+=a*devicePixelRatio;dy+=b*devicePixelRatio}else{camMode=false;yaw+=a*.008;pitch+=b*.008}schedule()});for(const ev of ['pointerup','pointercancel'])c.addEventListener(ev,()=>drag=null);
c.addEventListener('wheel',e=>{e.preventDefault();zoom=Math.max(.3,Math.min(4,zoom*Math.exp(-e.deltaY*.001)));document.getElementById('zoom').value=zoom;schedule()},{passive:false});
document.getElementById('reset').onclick=()=>{camMode=false;yaw=pitch=dx=dy=0;zoom=1;document.getElementById('zoom').value=1;schedule()};document.getElementById('top').onclick=()=>{camMode=false;yaw=0;pitch=-Math.PI/2;dx=dy=0;schedule()};document.getElementById('camera').onclick=()=>{camMode=true;dx=dy=0;zoom=1;document.getElementById('zoom').value=1;schedule()};for(const id of ['size','support','repeat'])document.getElementById(id).oninput=schedule;document.getElementById('zoom').oninput=e=>{zoom=+e.target.value;schedule()};window.addEventListener('resize',resize);resize();
</script></html>"""

def render(path,xyz,rgb,support,meta):
    xyz=np.asarray(xyz,dtype='<f4');rgb=np.asarray(rgb,dtype='u1');support=np.asarray(support,dtype='<i4')
    def enc(a):return base64.b64encode(a.tobytes()).decode('ascii')
    center=np.median(xyz,axis=0);radius=max(.05,float(np.percentile(np.linalg.norm(xyz-center,axis=1),95))*2)
    payload=dict(xyz=enc(xyz),rgb=enc(rgb),support=enc(support),center=center.tolist(),radius=radius,frames=meta['n_frames'],revisited=meta['revisited_voxels'],R=meta['frames'][0]['pose_R_world_to_camera'],T=meta['frames'][0]['pose_T_world_to_camera_m'],K=meta['frames'][0]['intrinsics'],shape=meta['native_image_shape'])
    Path(path).write_text(HTML.replace('PAYLOAD',json.dumps(payload,separators=(',',':'))),encoding='utf-8')
