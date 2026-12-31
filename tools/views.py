"""Panorama -> perspective views with segmentation + SfM-locked dense depth."""
from common import *
import cv2,onnxruntime as ort
from scipy.spatial import cKDTree
SZ=518;F=SZ/2/math.tan(math.radians(48))       # 96 deg square views
YAWS=(30,90,150,210,270,330);YAWS4=(45,135,225,315);PITCH=16
CAR,SKY,VEG,PEOPLE=(13,14,15,16,17,18),10,8,(11,12)   # cityscapes ids
_s={}
def net(n,th=8):
    if n not in _s:
        o=ort.SessionOptions();o.intra_op_num_threads=th;_s[n]=ort.InferenceSession(f'cache/nn/{n}.onnx',o)
    return _s[n]
M=np.array([.485,.456,.406],'f4');D=np.array([.229,.224,.225],'f4')
def pano_path(i): return f'cache/pano/{i}.jpg'
def fetch_panos(ids):
    os.makedirs('cache/pano',exist_ok=True);need=[i for i in ids if not os.path.exists(pano_path(i))]
    def b(g):
        for k,v in graph('',ids=','.join(g),fields='thumb_original_url').items():
            if isinstance(v,dict) and 'thumb_original_url' in v:
                d=get(v['thumb_original_url']);open(pano_path(k),'wb').write(d)
    pmap(b,[need[i:i+8] for i in range(0,len(need),8)],12)
def viewR(yaw,pitch=PITCH):
    """camera(pano)->view rotation; pano frame x right, y down, z fwd"""
    y,p=math.radians(yaw),math.radians(pitch)
    fw=np.array([math.sin(y)*math.cos(p),-math.sin(p),math.cos(y)*math.cos(p)]);rt=np.array([math.cos(y),0,-math.sin(y)])
    return np.stack([rt,np.cross(fw,rt),fw])
def pano_uv(d,W,H):
    lon=np.arctan2(d[...,0],d[...,2]);lat=np.arctan2(-d[...,1],np.hypot(d[...,0],d[...,2]))
    return ((lon/(2*np.pi)+.5)*W-.5).astype('f4'),((.5-lat/np.pi)*H-.5).astype('f4')
g=np.stack(np.meshgrid((np.arange(SZ)+.5-SZ/2)/F,(np.arange(SZ)+.5-SZ/2)/F),-1);RAY=np.concatenate([g,np.ones((SZ,SZ,1))],-1)
def crop(img,V,interp=cv2.INTER_AREA):
    u,v=pano_uv(RAY@V,img.shape[1],img.shape[0]);return cv2.remap(img,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)
def seg_pano(img):
    """label map at 2048x1024 in pano space (two square halves, wrap handled by overlap)"""
    s=cv2.resize(img,(2048,1024),interpolation=cv2.INTER_AREA);x=((s[...,::-1]/255.-M)/D).astype('f4')
    x=np.concatenate([x,x[:,:512]],1);out=np.zeros((256,640,19),'f4');w=np.zeros((1,640,1),'f4');t=np.minimum(np.arange(256),255-np.arange(256))[None,:,None]+1.
    for a in(0,684,1368):
        l=net('seg0').run(None,{'pixel_values':x[:,a:a+1024].transpose(2,0,1)[None]})[0][0].transpose(1,2,0);out[:,a//4:a//4+256]+=l*t;w[:,a//4:a//4+256]+=t
    out[:,:128]+=out[:,512:];w[:,:128]+=w[:,512:]
    return cv2.resize(out[:,:512]/w[:,:512],(2048,1024),interpolation=cv2.INTER_LINEAR).argmax(-1).astype('u1')
def seg_photo(img):
    """label map of a normal photo, at its own size"""
    h,w=img.shape[:2];s=cv2.resize(img,(round(w*1024/h),1024),interpolation=cv2.INTER_AREA);x=((s[...,::-1]/255.-M)/D).astype('f4');n=s.shape[1];out=np.zeros((256,(n+3)//4+1,19),'f4');t=np.minimum(np.arange(256),255-np.arange(256))[None,:,None]+1.;c=np.zeros((1,out.shape[1],1),'f4')
    for a in sorted({0,(n-1024)//4*4}):l=net('seg0').run(None,{'pixel_values':x[:,a:a+1024].transpose(2,0,1)[None]})[0][0].transpose(1,2,0);out[:,a//4:a//4+256]+=l*t;c[:,a//4:a//4+256]+=t
    m=(n-1024)//4+256;return cv2.resize(out[:,:m]/np.maximum(c[:,:m],1e-6),(w,h),interpolation=cv2.INTER_LINEAR).argmax(-1).astype('u1')
def depth(crop_bgr,uv,z):
    """relative disparity from the network, then global + local scale fitted to projected SfM points"""
    x=((crop_bgr[...,::-1]/255.-M)/D).astype('f4').transpose(2,0,1)[None]
    d=net('da').run(None,{'pixel_values':x})[0][0]
    p=d[np.clip(uv[:,1].astype(int),0,SZ-1),np.clip(uv[:,0].astype(int),0,SZ-1)];q=1/z
    if len(z)<60:return None
    rng=np.random.default_rng(0);best=(0,)
    for _ in range(300):
        i,j=rng.integers(0,len(z),2)
        if abs(p[i]-p[j])<.05*np.ptp(d):continue
        a=(q[i]-q[j])/(p[i]-p[j]);b=q[i]-a*p[i]
        if a<=0:continue
        n=(np.abs((a*p+b)/q-1)<.15).sum()
        if n>best[0]:best=(n,a,b)
    if best[0]<40:return None
    _,a,b=best
    for tol in(.15,.12):
        ok=np.abs((a*p+b)/q-1)<tol;w=1/q[ok];a,b=np.linalg.lstsq(np.stack([p[ok]*w,w],1),q[ok]*w,rcond=None)[0]
    e=np.maximum(a*d+b,1/200)
    r=np.log(q/np.maximum(a*p+b,1/200));ok=np.abs(r)<.35
    # local log-correction, joint in image space and disparity
    k=8;gy,gx=np.mgrid[k//2:SZ:k,k//2:SZ:k];lo=e[gy,gx]
    T=cKDTree(np.c_[uv[ok]/40,np.log(q[ok]/np.exp(r[ok]))*8]);dd,ii=T.query(np.c_[gx.ravel()/40,gy.ravel()/40,np.log(lo.ravel())*8],k=min(12,ok.sum()))
    w=np.exp(-dd**2/2)+1e-4*np.exp(-dd/4)+1e-12;c=(w*r[ok][ii]).sum(1)/(w.sum(1)+2e-4)
    return 1/(e*np.exp(cv2.resize(c.reshape(gx.shape).astype('f4'),(SZ,SZ),interpolation=cv2.INTER_CUBIC))),ok.mean()
