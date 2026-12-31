"""Real fronts for buildings away from the race loop: each street-facing wall gets one recent Mapillary photo, rectified.
plan -> cache/fronts_plan.json | bake [n] -> cache/fronts/*.jpg | pack -> public/data/fronts*"""
from common import *
import cv2,collections,re
from shapely import STRtree,LineString
SINCE=1672531200000                               # 2023-01-01
CAMH=2.2                                          # ponytail: one camera height for every vehicle; a per-sequence fit if fronts sit too high or low
def walls():
    """(building, first corner, ax,ay,bx,by, height): straight runs of footprint edges >=5 m, outside on the right of a->b"""
    B=json.load(open('public/data/buildings.json'));out=[]
    for q,b in enumerate(B):
        P=np.reshape(b[1:],(-1,2))/10.;n=len(P);E=np.roll(P,-1,0)-P;h=np.arctan2(E[:,1],E[:,0]);turn=np.abs((h-np.roll(h,1)+np.pi)%(2*np.pi)-np.pi)>.17
        area=(P[:,0]*np.roll(P[:,1],-1)-np.roll(P[:,0],-1)*P[:,1]).sum();assert area>0,q
        for s in np.flatnonzero(turn):
            e=s+1
            while not turn[e%n]and e-s<n:e+=1
            if np.hypot(*(P[e%n]-P[s]))>=5:out.append((q,int(s),int(e-s),*P[s],*P[e%n],b[0]))
    return B,out
def plan():
    B,W=walls();im=[i for i in load_images() if i['captured_at']>SINCE and i['quality_score']>.35 and i['camera_type']!='brown'];from scipy.spatial import cKDTree
    X=np.array([[i['x'],i['y']] for i in im]);T=cKDTree(X);S=STRtree([LineString(np.vstack([p:=np.reshape(b[1:],(-1,2))/10.,p[:1]])) for b in B])
    z=np.load('cache/route.npy');C=json.load(open('cache/plan.json'))['chunks'];z=np.concatenate([z[int(k*len(z)/len(C)):int((k+1)*len(z)/len(C))+1] for k,c in enumerate(C) if c]);loop=cKDTree(z);R=[None]*len(im);A=np.array([w[3:7] for w in W]);mid=(A[:,:2]+A[:,2:])/2;near=T.query_ball_point(mid,38);far=loop.query(mid)[0];out=[];why=collections.Counter()
    for wi,(q,s,ne,ax,ay,bx,by,h) in enumerate(W):
        if far[wi]<34:continue
        a=np.array([ax,ay]);b=np.array([bx,by]);L=np.hypot(*(b-a));d=(b-a)/L;n=np.array([d[1],-d[0]]);c=[]
        for k in near[wi]:
            r=X[k]-a;dist=r@n;u=r@d
            if dist<4:continue
            obl=max(abs(u),abs(L-u))/dist
            if obl>2.3 or abs(u-L/2)>dist*1.2:continue
            i=im[k]
            if i['pano']:px=i['width']/2/np.pi/dist;cov=1.
            else:
                if R[k] is None:R[k]=rodrigues(i['computed_rotation'])
                f=i['camera_parameters'][0];hw=.5*i['width']/max(i['width'],i['height']);hh=.5*i['height']/max(i['width'],i['height']);g=np.array([(np.r_[p-X[k],zz-CAMH]) for zz in(0.,h) for p in(a+(b-a)*t for t in(0,.25,.5,.75,1))])@R[k].T;ok=(g[:,2]>.5)&(np.abs(g[:,0]*f)<hw*g[:,2]*.98)&(np.abs(g[:,1]*f)<hh*g[:,2]*.98);cov=ok.mean();px=f*2048/dist
                if cov<.9:why['frame']+=1;continue
            c.append((min(px,90)/90*(1-.25*obl/2.3)*(.6+.4*i['quality_score'])*(1. if i['captured_at']>1735689600000 else .85),k))
        if not c:continue
        c.sort(reverse=True);good=[]
        for sc,k in c[:12]:
            ray=[LineString([X[k],a+(b-a)*t+n*.4]) for t in(.15,.5,.85)]
            hit=[r for r in ray if any(int(j)!=q or True for j in S.query(r,predicate='intersects'))]
            if not hit:good.append((round(sc,3),im[k]['id']))
            if len(good)==3:break
        if good:out.append(dict(b=q,s=s,n=ne,a=[ax,ay],e=[bx,by],h=h,im=good))
        else:why['blocked']+=1
    json.dump(out,open('cache/fronts_plan.json','w'));I={i['id']:i for i in im};print(len(W),'walls;',len(out),'planned on',len({o['b'] for o in out}),'buildings; tall',len({o['b'] for o in out if o['h']>9}),why,'pano',sum(I[o['im'][0][1]]['pano'] for o in out),'images',len({j for o in out for _,j in o['im']}),'first',len({o['im'][0][1] for o in out}))
def fetch(ids):
    need=[i for i in ids if not os.path.exists(f'cache/fronts/src/{i}.jpg')];os.makedirs('cache/fronts/src',exist_ok=True)
    def g(b):
        for k,v in graph('',ids=','.join(b),fields='thumb_2048_url,thumb_original_url,camera_type').items():
            u=v.get('thumb_original_url' if v.get('camera_type') in('spherical','equirectangular') else 'thumb_2048_url')
            if u:open(f'cache/fronts/src/{k}.jpg','wb').write(get(u))
    def safe(b):
        try:g(b)
        except Exception as e:print('fetch',str(e)[:80])
    pmap(safe,[need[i:i+8] for i in range(0,len(need),8)],8)
def rays(i,D,W,H):
    """world directions -> pixel in a W x H version of image i, and depth sign"""
    c=D@rodrigues(i['computed_rotation']).T
    if i['pano']:
        from views import pano_uv
        return *pano_uv(c,W,H),np.ones(c.shape[:-1],bool)
    f,k1,k2=i['camera_parameters'][:3];z=np.maximum(c[...,2],1e-3);x,y=c[...,0]/z,c[...,1]/z;r=x*x+y*y;q=f*(1+k1*r+k2*r*r);s=max(W,H);u,v=x*q*s+W/2-.5,y*q*s+H/2-.5
    return u.astype('f4'),v.astype('f4'),(c[...,2]>.1)&(u>0)&(v>0)&(u<W-1)&(v<H-1)
def rect(o,i,off=(0.,0.),pad=.25,ppm=None,cam=CAMH):
    """photo i projected on wall o (moved off[0] metres towards the street and turned by slope off[1]), with pad*size context around it; u grows a->b, left to right seen from outside"""
    a,b=np.array(o['a']),np.array(o['e']);L=np.hypot(*(b-a));d=(b-a)/L;n=np.array([d[1],-d[0]]);h=o['h'];px=max(2.5,pad*L);top=h*1.35+2;bot=-1.;ppm=ppm or min(48,1000/(L+2*px))
    w_,h_=int((L+2*px)*ppm),int((top-bot)*ppm);u,z=np.meshgrid(-px+(np.arange(w_)+.5)/ppm,top-(np.arange(h_)+.5)/ppm);v=off[0]+off[1]*(u-L/2);P=np.stack([a[0]+u*d[0]+v*n[0]-i['x'],a[1]+u*d[1]+v*n[1]-i['y'],z-cam],-1)
    im=cv2.imread(f"cache/fronts/src/{i['id']}.jpg");mu,mv,ok=rays(i,P,im.shape[1],im.shape[0]);r=cv2.remap(im,mu,mv,cv2.INTER_AREA if 0 else cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP if i['pano'] else cv2.BORDER_CONSTANT);r[~ok]=0
    return r,ok,dict(ppm=ppm,px=px,top=top,L=L)
def demo(n=24,seed=1):
    n=int(n);pl=json.load(open('cache/fronts_plan.json'));I={i['id']:i for i in load_images()};rng=np.random.default_rng(int(seed));S=[pl[k] for k in rng.permutation(len(pl))[:n]];fetch([o['im'][0][1] for o in S]);T=[]
    for o in S:
        i=I[o['im'][0][1]];r,ok,m=rect(o,i);p=m['ppm'];x0,x1=int(m['px']*p),int((m['px']+m['L'])*p);cv2.rectangle(r,(x0,int((m['top']-o['h'])*p)),(x1,int(m['top']*p)),(0,0,255),2);k=min(460/r.shape[1],300/r.shape[0]);r=cv2.resize(r,None,fx=k,fy=k,interpolation=cv2.INTER_AREA);t=np.zeros((300,460,3),'u1');t[:r.shape[0],:r.shape[1]]=r;cv2.putText(t,f"{o['b']} {'pano' if i['pano'] else 'persp'} {m['L']:.0f}x{o['h']:.0f}m {o['im'][0][0]}",(4,14),0,.45,(0,255,255),1);T.append(t)
    cv2.imwrite('cache/fronts/demo.jpg',np.vstack([np.hstack(T[k:k+4]) for k in range(0,len(T)//4*4,4)]))
def get_all():
    """everything bake needs, first choices and spares"""
    pl=json.load(open('cache/fronts_plan.json'));I={i['id']:i for i in load_images()};ids=list(dict.fromkeys(j for r in range(3) for o in pl for _,j in o['im'][r:r+1]));C={I[j]['sfm_cluster']['id']:I[j]['sfm_cluster']['url'] for j in ids if 'url' in I[j]['sfm_cluster']}
    def f(c):
        p=f'cache/fronts/pts/{c}.npy'
        if os.path.exists(p):return
        try:
            q=f'cache/sfm/{c}.json';rec=json.load(open(q)) if os.path.exists(q) else json.loads(zlib.decompress(get(C[c])));P=[]
            for r in rec:
                a=r['reference_lla'];o=np.array([*xy(a['longitude'],a['latitude']),a.get('altitude',0)])
                if r['points']:P.append(np.array([v['coordinates'] for v in r['points'].values()])+o)
            np.save(p,np.concatenate(P) if P else np.zeros((0,3)))
        except Exception as e:print('cluster',str(e)[:80])
    os.makedirs('cache/fronts/pts',exist_ok=True);pmap(f,list(C),6);print('clusters',len(os.listdir('cache/fronts/pts')),flush=True)
    for k in range(0,len(ids),200):fetch(ids[k:k+200]);print(k,flush=True)
_pt={}
def offset(o,i):
    """distance the photographed front really stands from the footprint wall, + = nearer the street; None if the 3D points don't show it"""
    c=i['sfm_cluster']['id'];f=f'cache/fronts/pts/{c}.npy'
    if not os.path.exists(f):return None
    if c not in _pt:_pt.clear();_pt[c]=np.load(f)
    p=_pt[c];a,b=np.array(o['a']),np.array(o['e']);L=np.hypot(*(b-a));d=(b-a)/L;n=np.array([d[1],-d[0]]);q=p[:,:2]-a;k=(np.abs(q-(b-a)/2)<L/2+9).all(1);q=q[k];z=p[k,2]
    if len(q)<30:return None
    u,v=q@d,q@n;k=(u>-1)&(u<L+1)&(v>-7)&(v<8);u,v,z=u[k],v[k],z[k];cam=(np.array([i['x'],i['y']])-a)@n
    k=v<cam-2.5;u,v,z=u[k],v[k],z[k]
    if len(v)<25:return None
    z=z-np.percentile(z,5);k=z>1.;u,v,z=u[k],v[k],z[k]                    # leave the pavement out
    if len(v)<20:return None
    # a wall is many points on one line, spread along its length; the line may be turned a little against the footprint
    w=(u-L/2);cell=(u/L*10).astype(int);rng=np.random.default_rng(0);I=rng.integers(0,len(u),(500,2));best=(0,);wt=1/(1+np.bincount(cell-cell.min())[cell-cell.min()]/20)
    for i0,i1 in I:
        if abs(w[i0]-w[i1])<L*.25:continue
        sl=(v[i1]-v[i0])/(w[i1]-w[i0]);t=v[i0]-sl*w[i0]
        if abs(sl)>.45 or abs(t)>6.5:continue
        m=np.abs(v-t-sl*w)<.3;q=wt[m].sum()*len(np.unique(cell[m]))**.5*math.exp(-abs(t)/9-abs(sl))
        if q>best[0]:best=(q,m)
    if not best[0]:return None
    m=best[1]
    if m.sum()<10 or len(np.unique(cell[m]))<4:return None
    sl,t=np.polyfit(w[m],v[m],1);return float(t),float(sl),float(np.percentile(z[m],96)) if m.sum()>=25 else 0.
GOOD=(2,);SKYC=10
def segm(r,th=4):
    from views import net,M,D
    H,W=r.shape[:2];k=min(1,768/max(H,W));h,w=max(1,int(H*k)),max(1,int(W*k));x=np.zeros((-(-h//32)*32,-(-w//32)*32,3),'f4');x[:h,:w]=((cv2.resize(r,(w,h),interpolation=cv2.INTER_AREA)[...,::-1]/255.-M)/D)
    l=net('seg0',th).run(None,{'pixel_values':x.transpose(2,0,1)[None]})[0][0].transpose(1,2,0);l=cv2.resize(l,(x.shape[1],x.shape[0]))[:h,:w];return cv2.resize(l,(W,H)).argmax(-1).astype('u1')
def front(o,I,PX=512):
    """(image, height, score, why). The photo decides the height: up to where the building meets the sky"""
    L=np.hypot(o['e'][0]-o['a'][0],o['e'][1]-o['a'][1]);acc=None;why=[]
    for sc,j in o['im']:
        i=I[j]
        if not os.path.exists(f'cache/fronts/src/{j}.jpg') or os.path.getsize(f'cache/fronts/src/{j}.jpg')<9999:why.append('nofile');continue
        off=offset(o,i)
        guess=off is None;zt=0. if guess else off[2];off=(0.,0.) if guess else off[:2]
        oo={**o,'h':max(o['h'],9.)}if acc is None else {**o,'h':max(acc[1],9.)}
        r,ok,m=rect(oo,i,off,.2);p=m['ppm'];l=segm(r);x0,x1=int(m['px']*p),int((m['px']+L)*p);y0=int(m['top']*p);R,K,G=r[:y0,x0:x1],ok[:y0,x0:x1],l[:y0,x0:x1]
        b=np.isin(G,GOOD)&K
        if acc is None:
            top=[]                                                     # roof line per column: highest building pixel with sky straight above
            for x in range(0,b.shape[1],4):
                y=np.flatnonzero(b[:,x])
                if len(y)>10 and y[0]>4 and (G[max(0,y[0]-6):y[0],x]==SKYC).mean()>.5:top.append((y0-y[0])/p)
            if len(top)<b.shape[1]/4*.45:
                if o['h']>9 and K.mean()>.9 and b.mean()>.8:h=o['h']      # higher than the photo shows
                elif zt>3:h=zt+.4;top=[h]                              # roof hidden by trees or taller houses behind: top of the 3D points
                else:why.append('noroof');continue
            else:
                h=float(np.median(top))
                if np.percentile(top,75)-np.percentile(top,25)>max(1.2,.25*h):why.append('ragged');continue
            if not 2.4<=h<=60:why.append('height');continue
        else:h=acc[1]
        y=int(round(y0-h*p))
        if y<0:why.append('cut');continue
        F,bb=R[y:],b[y:]
        low=np.isin(G[y:],(0,1,9)).mean();fr=bb.mean();sky=(G[y:]==SKYC).mean()
        if acc is None:
            if fr<(.8 if guess else .72) or low>.1 or sky>.07:why.append(f'cover{fr:.2f}');continue
            gy=cv2.cvtColor(F,6);sharp=cv2.Laplacian(cv2.resize(gy,(256,256),interpolation=cv2.INTER_AREA),cv2.CV_32F).std()
            if sharp<9 or not 38<gy.mean()<225:why.append('dull');continue
            acc=[cv2.resize(F,(PX,PX),interpolation=cv2.INTER_AREA),h,fr*sc,cv2.resize(bb.astype('u1'),(PX,PX),interpolation=0)>0,off]
        break
    if acc is None:return None,why
    im,h,s,mk,off=acc;hole=cv2.dilate((~mk).astype('u1'),np.ones((5,5),'u1'))   # thin occluders (poles, people) are painted over from their surroundings
    n,lb,st,_=cv2.connectedComponentsWithStats(hole)
    small=np.isin(lb,[k for k in range(1,n) if min(st[k,2],st[k,3])<PX*.09 and st[k,4]<PX*PX*.03]).astype('u1')
    return cv2.inpaint(im,small,4,cv2.INPAINT_TELEA),round(h,2),round(s,3),[round(x,2) for x in off]
def job(a):
    k,o,i=a
    try:return k,o,front(o,i)
    except Exception as e:return k,o,(None,['err '+repr(e)[:90]])
def bake(n=None,sheet='cache/fronts/sheet.jpg',P=3):
    from multiprocessing import Pool
    pl=json.load(open('cache/fronts_plan.json'));I={i['id']:i for i in load_images()};ks=list(range(len(pl)))
    if n and int(n):ks=sorted(np.random.default_rng(2).permutation([k for k in ks if os.path.exists(f"cache/fronts/src/{pl[k]['im'][0][1]}.jpg")])[:int(n)].tolist())
    ks.sort(key=lambda k:I[pl[k]['im'][0][1]]['sfm_cluster']['id']);J=[(k,pl[k],{j:I[j] for _,j in pl[k]['im']}) for k in ks];cv2.setNumThreads(2);T=[];why=collections.Counter();idx={};os.makedirs('cache/fronts/out',exist_ok=True)
    with Pool(int(P)) as po:
        for c,(k,o,r) in enumerate(po.imap(job,J,4)):
            if c%100==0:print(c,len(idx),flush=True)
            if r[0] is None:why[re.sub('[0-9.]+','',r[1][-1])]+=1;continue
            cv2.imwrite(f'cache/fronts/out/{k}.png',r[0]);idx[k]=dict(b=o['b'],s=o['s'],n=o['n'],h=r[1],h0=o['h'],q=r[2],off=r[3]);t=cv2.resize(r[0],(200,200),interpolation=cv2.INTER_AREA);cv2.putText(t,f"{k} {np.hypot(o['e'][0]-o['a'][0],o['e'][1]-o['a'][1]):.0f}x{r[1]:.0f} ({o['h']:.0f}) {r[3][0]:.1f} {r[3][1]:.2f}",(3,13),0,.42,(0,255,255),1);T.append(t)
    json.dump(idx,open('cache/fronts/idx.json' if not n or not int(n) else 'cache/fronts/idx_demo.json','w'));print(len(ks),'walls',len(idx),'accepted',why)
    T+=[np.zeros((200,200,3),'u1')]*(-len(T)%9)
    for p in range(0,len(T),72):cv2.imwrite(sheet.replace('.jpg',f'{p//72}.jpg'),np.vstack([np.hstack(T[k:k+9]) for k in range(p,min(p+72,len(T)),9)]))
def pack():
    """accepted fronts (hand-picked keys in cache/fronts/keep.txt) -> one picture per 300 m tile + index; photo heights go into buildings.json"""
    pl=json.load(open('cache/fronts_plan.json'));idx=json.load(open('cache/fronts/idx.json'));keep=open('cache/fronts/keep.txt').read().split();B,W=walls();M={tuple(np.round(w[3:7],1)):w for w in W};T=collections.defaultdict(list);H={};lost=0;S=384;os.makedirs('public/tex/f',exist_ok=True)
    for k in keep:
        o=pl[int(k)];w=M.get(tuple(np.round(o['a']+o['e'],1)))
        if w is None:lost+=1;continue                                # world.py changed this footprint since plan
        im=cv2.resize(cv2.imread(f'cache/fronts/out/{k}.png'),(S,S),interpolation=cv2.INTER_AREA).astype('f4');im*=np.clip(118/im.mean(),.8,1.35);im=np.clip(im,0,255).astype('u1');L=np.hypot(w[5]-w[3],w[6]-w[4]);H.setdefault(w[0],[]).append((L,idx[k]['h']));T[f'{int(o["a"][0]//300)}_{int(o["a"][1]//300)}'].append((w,im))
    for q,v in H.items():B[q][0]=max(v)[1]
    json.dump(B,open('public/data/buildings.json','w'),separators=(',',':'));out={}
    for t,v in T.items():
        n=math.ceil(len(v)**.5);A=np.zeros((-(-len(v)//n)*S,n*S,3),'u1');I=[]
        for j,(w,im) in enumerate(v):y,x=j//n*S,j%n*S;A[y:y+S,x:x+S]=im;I.append([w[0],w[1],w[2],x//S,y//S])
        cv2.imwrite(f'public/tex/f/{t}.webp',A,[cv2.IMWRITE_WEBP_QUALITY,80]);out[t]=dict(n=n,m=A.shape[0]//S,c=[round(float(c)/255,3) for c in A[A.sum(2)>0].mean(0)[::-1]],w=I)
    json.dump(out,open('public/data/fronts.json','w'),separators=(',',':'));print('packed',sum(map(len,T.values())),'fronts on',len(H),'buildings in',len(T),'pictures; footprint changed:',lost,'; MB',sum(os.path.getsize(f'public/tex/f/{t}.webp') for t in T)/1e6)
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
