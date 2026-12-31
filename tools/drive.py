"""Streets without panoramas: recent wide dashcam photos of many trips, placed jointly (COLMAP).
sfm <name> <from> <to> [22] [since]: photos along these metres of the route, up to 22 m beside it (32 takes in the other carriageway of Africa Avenue) -> cache/dash/<name>/ (photos, model)
join <name> <k> <k>: use them for these sections
maps <name>: each photo as a partly filled panorama with labels and coarse depth, for relief.py"""
from common import *
import cv2,shutil,collections
from scipy.spatial import cKDTree
def route():
    r=np.load('cache/route.npy');t=np.roll(r,-3,0)-np.roll(r,3,0);t/=np.hypot(*t.T)[:,None];return r,t
def half(i):
    """half the horizontal field of view in degrees; many trips have a second, narrow camera"""
    c=(list(i.get('camera_parameters') or [9])+[0,0])[:3];x=np.linspace(0,3,3001);q=c[0]*x*(1+c[1]*x**2+c[2]*x**4);return math.degrees(math.atan(x[np.argmax(q>=.5)])) if (q>=.5).any() else 0
def pick(a,b,wide=22,since=1.7e12):
    """daylight photos of every camera. Mapillary's lens values jump within one trip, so each kind of camera gets one common lens; at most one photo per trip and 4 m, about 30 per section and direction"""
    r,t=route();G=collections.defaultdict(list)
    for i in load_images():
        if not i['pano'] and i['captured_at']>since and i['camera_type']=='perspective' and i.get('camera_parameters') and 6.7<(i['captured_at']/3.6e6+3)%24<18.2:G[i['width'],i['height'],i['captured_at']>1.77e12].append(i)
    c=collections.defaultdict(list);T=cKDTree(r)
    for g in G.values():
        q=np.array([(list(i['camera_parameters'])+[0,0])[:3] for i in g]);h=np.array([half(i) for i in g])
        if g[0]['width']==1920:q=q[h>=44] if (h>=44).any() else q                       # the wide dashcam; its low values are errors
        if len(q)<20:continue
        K=np.median(q,0).tolist();d,j=T.query([[i['x'],i['y']] for i in g])
        for i,dd,k in zip(g,d,j):
            h=math.radians(i['computed_compass_angle'] or 0);H=[math.sin(h),math.cos(h)]
            if dd<wide and a<=k<b:c[int(k)//48,H@t[k]>0].append(dict(id=str(i['id']),seq=i['sequence'],s=int(k),x=i['x'],y=i['y'],z=i['z'],h=H,cam=K,w=i['width'],at=i['captured_at']))
    out=[]
    for g in c.values():
        u={}
        for p in sorted(g,key=lambda p:p['at']):u.setdefault((p['seq'],round(p['x']/4),round(p['y']/4)),p)
        n=collections.defaultdict(list)
        for p in u.values():n[p['seq']].append(p)
        take=[]
        for x in sorted(n.values(),key=lambda x:(x[0]['w']==1920,-len(x))):              # whole trips: sharp phone photos first, then the ones with most photos here
            if len(take)<(15 if x[0]['w']!=1920 else 30):take+=x
        out+=take
    return out
def download(P,d):
    need=[p for p in P if not os.path.exists(f"{d}/img/{p['seq']}/{p['id']}.jpg")]
    for p in P:os.makedirs(f"{d}/img/{p['seq']}",exist_ok=True)
    def f(g):
        u=graph('',ids=','.join(p['id'] for p in g),fields='thumb_original_url')
        for p in g:
            if 'thumb_original_url' in u.get(p['id'],{}):open(f"{d}/img/{p['seq']}/{p['id']}.jpg",'wb').write(get(u[p['id']]['thumb_original_url']))
    pmap(f,[need[i:i+8] for i in range(0,len(need),8)],12)
def dashboard(h=1080,w=1920):
    """what belongs to the car: bonnet, dashboard and its reflection in the windscreen"""
    x=np.arange(w)/w;return np.arange(h)[:,None]/h>(.60+.08*np.sin(np.pi*x))[None]
def sfm(name,a,b,wide=22,since=1.7e12):
    import pycolmap as pc
    d=f'cache/dash/{name}';P=pick(a,b,wide,since);os.makedirs(d,exist_ok=True);download(P,d);P=[p for p in P if os.path.exists(f"{d}/img/{p['seq']}/{p['id']}.jpg")];json.dump(P,open(d+'/photos.json','w'));print('photos',len(P),'trips',len({p['seq'] for p in P}),flush=True);t0=time.time()
    cv2.imwrite(d+'/mask.png',(~dashboard()*255).astype('u1'));db=d+'/db.db'
    if os.path.exists(db):os.remove(db)
    name_=lambda p:f"{p['seq']}/{p['id']}.jpg";ro=pc.ImageReaderOptions();ro.camera_model='RADIAL';ro.camera_mask_path=d+'/mask.png';ro.default_focal_length_factor=.55;eo=pc.FeatureExtractionOptions();eo.num_threads=12;eo.sift.max_num_features=6000;
    for own in(1,0):                                                                     # only the dashcam has a dashboard in the picture
        q=[name_(p) for p in P if (p['w']==1920)==own];ro.camera_mask_path=d+'/mask.png' if own else '';eo.num_threads=12 if own else 4;eo.max_image_size=1920 if own else 2400     # memory
        if q:pc.extract_features(db,d+'/img',q,pc.CameraMode.PER_FOLDER,ro,eo)
    print('features',round(time.time()-t0),flush=True)
    with pc.Database.open(db) as D:
        im={i.name:i for i in D.read_all_images()}
        for p in P:
            c=D.read_camera(im[name_(p)].camera_id);f,k1,k2=(list(p['cam'])+[0,0])[:3];m=max(c.width,c.height);c.params=[f*m,c.width/2,c.height/2,k1,k2];c.has_prior_focal_length=True;D.update_camera(c)
    X=np.array([[p['x'],p['y']] for p in P]);H=np.array([p['h'] for p in P]);T=cKDTree(X);E=set()
    for i in range(len(P)):
        q=[j for j in T.query_ball_point(X[i],38) if j!=i and H[i]@H[j]>.7];q.sort(key=lambda j:np.hypot(*(X[j]-X[i])))
        for j in q[:16]+[j for j in q if P[j]['seq']==P[i]['seq']][:5]:E.add((min(i,j),max(i,j)))
    open(d+'/pairs.txt','w').write('\n'.join(f'{name_(P[i])} {name_(P[j])}' for i,j in sorted(E)));po=pc.ImportedPairingOptions();po.match_list_path=d+'/pairs.txt';mo=pc.FeatureMatchingOptions();mo.num_threads=12;pc.match_image_pairs(db,mo,po);print('pairs',len(E),round(time.time()-t0),flush=True)
    solve(name)
def solve(name):
    """photos + matches -> poses"""
    import pycolmap as pc
    d=f'cache/dash/{name}';t0=time.time();P={p['id']:p for p in json.load(open(d+'/photos.json'))}
    with pc.Database.open(d+'/db.db') as D:
        K={i.camera_id:P[os.path.basename(i.name)[:-4]]['cam'] for i in D.read_all_images()}                     # one lens per kind of camera; freed, the focal length runs away on a straight drive
        for c in D.read_all_cameras():f,k1,k2=K[c.camera_id];c.params=[f*max(c.width,c.height),c.width/2,c.height/2,k1,k2];D.update_camera(c)
    shutil.rmtree(d+'/model',ignore_errors=True);os.makedirs(d+'/model');o=pc.IncrementalPipelineOptions();o.num_threads=14;o.min_model_size=12;o.ba_refine_principal_point=o.ba_refine_focal_length=o.ba_refine_extra_params=False;R=pc.incremental_mapping(d+'/db.db',d+'/img',d+'/model',o)
    for k,m in R.items():print('model',k,m.summary())
    print('solved',round(time.time()-t0),flush=True)
def fit2(c,X):
    """similarity in the plane c -> X, robust against single bad fixes: matrix, shift, error of each"""
    w=np.ones(len(c))
    for _ in range(40):mu,mv=(c*w[:,None]).sum(0)/w.sum(),(X*w[:,None]).sum(0)/w.sum();p,q=c-mu,X-mv;a=(w*(p*q).sum(1)).sum();b=(w*(p[:,0]*q[:,1]-p[:,1]*q[:,0])).sum();M=np.array([[a,-b],[b,a]])/(w*(p*p).sum(1)).sum();e=np.linalg.norm(p@M.T+mv-X,axis=1);w=1/(1+(e/.7)**2)**2
    return M,mv-M@mu,e
def world(name,reach=60):
    """every joint model (the two directions seldom connect) and, for every 48 m section, the frame that fits it best to Mapillary's positions (a long model bends by some metres) -> world.npz"""
    import pycolmap as pc,glob
    d=f'cache/dash/{name}';P={p['id']:p for p in json.load(open(d+'/photos.json'))};cams=[];PT=[];fr=[];done=set();off=0
    for mi,m in enumerate(sorted((pc.Reconstruction(x) for x in glob.glob(d+'/model/*/')),key=lambda m:-m.num_reg_images())):
        I=[i for i in m.images.values() if i.has_pose and os.path.basename(i.name)[:-4] not in done];k=[os.path.basename(i.name)[:-4] for i in I]
        if len(I)<12:continue
        done|=set(k);X=np.array([[P[j]['x'],P[j]['y']] for j in k]);s=np.array([P[j]['s'] for j in k]);C=np.array([i.projection_center() for i in I]);R=np.stack([i.cam_from_world().rotation.matrix() for i in I]);pid=list(m.points3D);pts=np.array([m.points3D[j].xyz for j in pid]);at={j:n+off for n,j in enumerate(pid)}
        for q in range(s.min()//48,s.max()//48+1):
            e=np.flatnonzero(np.abs(s-q*48-24)<reach)
            for _ in range(2):                                                             # dashcams are mounted level; second round without photos that do not fit
                if len(e)<12 or np.ptp(X[e],0).max()<30:break
                z=-np.median(R[e][:,1],0);z/=np.linalg.norm(z);x=np.cross(z,[.3,.5,.8]);x/=np.linalg.norm(x);L=np.stack([x,np.cross(z,x),z]);M,sh,er=fit2((C[e]@L.T)[:,:2],X[e]);ok=(er<2)&(R[e][:,1]@-z>.98);e,er=e[ok],er[ok]
            else:
                if len(e)<10:continue
                sc=math.sqrt(np.linalg.det(M));Q=np.zeros((3,3));Q[:2,:2]=M;Q[2,2]=sc;Q=Q@L;fr.append((q,Q,np.r_[sh,-np.median((C[e]@Q.T)[:,2])],[k[j] for j in e],mi));print('model',mi,'section',q,'photos',len(e),'error m',np.percentile(er,[50,90]).round(2),'scale',round(sc,2))
        cams+=[dict(id=a,R=r,C=c,p=np.array(i.camera.params),ob=np.array([(at[q.point3D_id],*q.xy) for q in i.points2D if q.has_point3D()]).reshape(-1,3),seq=P[a]['seq'],s=int(t),m=mi) for a,r,c,i,t in zip(k,R,C,I,s)];PT.append(np.c_[pts,np.full(len(pts),mi)]);off+=len(pts)
    PT=np.concatenate(PT);np.savez(d+'/world.npz',id=[c['id'] for c in cams],C=[c['C'] for c in cams],R=[c['R'] for c in cams],pts=PT[:,:3],pm=PT[:,3],m=[f[4] for f in fr],k=[f[0] for f in fr],A=np.stack([f[1] for f in fr]),B=np.stack([f[2] for f in fr]),use=np.stack([np.isin([c['id'] for c in cams],f[3]) for f in fr]))
    return cams,PT[:,:3],fr
def pixel(v,p):
    """camera rays -> pixel (COLMAP RADIAL), and whether the ray is inside the lens model"""
    f,cx,cy,k1,k2=p;z=np.maximum(v[...,2],1e-6);x,y=v[...,0]/z,v[...,1]/z;q=x*x+y*y;d=1+k1*q+k2*q*q;ok=(v[...,2]>.15)&(1+3*k1*q+5*k2*q*q>.05);return f*x*d+cx,f*y*d+cy,ok
def maps(name):
    """every photo becomes a panorama with one filled patch, labels and coarse depth, so that relief.py can work on it like on a real one"""
    from views import seg_photo,depth as net_depth,viewR,RAY,SZ,F,pano_path
    d=f'cache/dash/{name}';cams,pts,fr=world(name);used={i for f in fr for i in f[3]};cams=[c for c in cams if c['id'] in used];os.makedirs('cache/pano',exist_ok=True)
    lon=(np.arange(5760)+.5)/5760*2*np.pi-np.pi;lat=np.pi/2-(np.arange(2880)+.5)/2880*np.pi;A,E=np.meshgrid(lon,lat);D=np.dstack([np.cos(E)*np.sin(A),-np.sin(E),np.cos(E)*np.cos(A)]).astype('f4');own=dashboard()
    def one(c):
        o=f"cache/depth/{c['id']}.npz"
        if os.path.exists(o):return
        im=cv2.imread(f"{d}/img/{c['seq']}/{c['id']}.jpg");h,w=im.shape[:2];u,v,ok=pixel(D,c['p']);ok&=(u>2)&(v>2)&(u<w-3)&(v<h-3);u,v=u.astype('f4'),v.astype('f4');P=cv2.remap(im,u-.5,v-.5,cv2.INTER_CUBIC);P[~ok]=0;cv2.imwrite(pano_path(c['id'])+'.part.jpg',P,[cv2.IMWRITE_JPEG_QUALITY,95]);os.replace(pano_path(c['id'])+'.part.jpg',pano_path(c['id']))
        l=seg_photo(im);l[own if w==1920 else np.zeros_like(own,shape=l.shape)]=13;L=cv2.remap(l,u-.5,v-.5,cv2.INTER_NEAREST);L[~ok]=13;L=L[1::3,1::3];L=cv2.resize(L,(2048,1024),interpolation=cv2.INTER_NEAREST);out=dict(L=L);z=pts[c['ob'][:,0].astype(int)];f=min((f for f in fr if f[4]==c['m']),key=lambda f:abs(f[0]*48+24-c['s']));X=(z-c['C'])@c['R'].T*np.cbrt(np.linalg.det(f[1]))      # metres
        for y in(22,338):                                                    # coarse depth of the left and the right half
            V=viewR(y);q=RAY@V;a,b,k=pixel(q,c['p']);k&=(a>0)&(b>0)&(a<w)&(b<h);cr=cv2.remap(im,(a-.5).astype('f4'),(b-.5).astype('f4'),cv2.INTER_LINEAR);cr[~k]=0;x=X@V.T;uv=x[:,:2]/x[:,2:]*F+SZ/2;e=(x[:,2]>1.5)&(x[:,2]<90)&(uv>0).all(1)&(uv<SZ).all(1);r=net_depth(cr,uv[e],x[e,2])
            if r is not None:q=r[0].astype('f2');q[~k]=np.nan;out[f'd{y}']=cv2.resize(q.astype('f4'),(385,385),interpolation=cv2.INTER_NEAREST).astype('f2')
        np.savez_compressed(o+'.part.npz',**out);os.replace(o+'.part.npz',o)
    t0=time.time();pmap(one,cams,3);print('maps',len(cams),round(time.time()-t0))
def join(name,a,b):
    """sections a..b of the plan are built from these photos"""
    P=json.load(open('cache/plan.json'))
    for k in range(a,b+1):
        assert not P['chunks'][k] or 'dash' in P['chunks'][k],k
        P['chunks'][k]=dict(a=k*48,dash=name,cams=[])
    json.dump(P,open('cache/plan.json','w'))
if __name__=='__main__':
    if sys.argv[1]=='sfm':sfm(sys.argv[2],*map(int,sys.argv[3:6]),*map(float,sys.argv[6:]))
    if sys.argv[1]=='maps':maps(sys.argv[2])
    if sys.argv[1]=='solve':solve(sys.argv[2])
    if sys.argv[1]=='join':join(sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
    if sys.argv[1]=='world':world(sys.argv[2])
