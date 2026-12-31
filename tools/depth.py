"""Per planned panorama: label map + 4 SfM-locked depth views -> cache/depth/<id>.npz. Usage: depth.py part nparts [chunk]"""
from views import *
part,n=int(sys.argv[1]),int(sys.argv[2]);only=int(sys.argv[3]) if len(sys.argv)>3 else None
cv2.setNumThreads(2);os.makedirs('cache/depth',exist_ok=True)
z=np.load('cache/sfm.npz');P,pc,C,R,ids,cc=(z[k] for k in('pts','pc','C','R','id','cc'))
pl=json.load(open('cache/plan.json'))['chunks']
js=sorted({x for k,c in enumerate(pl) if c and (only is None or k==only) for x in c['cams']})[part::n]
fetch_panos([ids[j] for j in js]);import views
views.net('seg0',16//n);views.net('da',16//n);t=time.time()
for m,j in enumerate(js):
    f=f'cache/depth/{ids[j]}.npz'
    if os.path.exists(f) or not os.path.exists(pano_path(ids[j])):continue
    img=cv2.imread(pano_path(ids[j]));L=seg_pano(img);p=P[pc==cc[j]];p=p[np.abs(p-C[j]).max(1)<110];X=(p-C[j])@R[j].T;D={}
    for y in YAWS4:
        V=viewR(y);Y=X@V.T;ok=(Y[:,2]>1.5)&(Y[:,2]<100);Y=Y[ok];uv=Y[:,:2]/Y[:,2:]*F+SZ/2;ok=((uv>0)&(uv<SZ)).all(1)
        r=depth(crop(img,V),uv[ok],Y[ok,2])
        if r:D[f'd{y}']=cv2.resize(np.minimum(r[0],200).astype('f4'),(385,385),interpolation=cv2.INTER_NEAREST).astype('f2')
    np.savez_compressed(f[:-4]+'.tmp.npz',L=L[::2,::2],**D);os.replace(f[:-4]+'.tmp.npz',f)
    if m%20==0:print(part,m,len(js),round(time.time()-t),flush=True)
