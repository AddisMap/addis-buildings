"""cache/chunk/* -> public/data/c/*, chunks.json, cache/things.json, web textures"""
from common import *
from plan import frame,CH
import cv2,struct
from tidy import shown,pieces,corners
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
r,tan=frame();RT=cKDTree(r);os.makedirs('public/data/c',exist_ok=True);P=json.load(open('cache/plan.json'))['chunks'];lift=np.array(json.load(open('public/data/world.json'))['lift']);W=[cv2.IMWRITE_WEBP_QUALITY]
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from shapely.geometry import LineString,Point,Polygon
from shapely.strtree import STRtree
import shapely
from shapely import points,unary_union
_w=json.load(open('public/data/world.json'))['roads'];CAR=[LineString(np.reshape(x['p'],(-1,2))).buffer(min(x['w'],8)/2+.6) for x in _w if x['c'] not in('service','pedestrian') and not x['l']];CT=STRtree(CAR);LIM=np.full(len(CAR),99.);LN=np.array([LineString(np.reshape(x['p'],(-1,2))) for x in _w if x['c'] not in('service','pedestrian') and not x['l']],object)
def carve(v,f,uv):
    """cut a gap where a reconstructed wall stands across a street; full height, so that two houses with a lane between them remain"""
    c=v[f];lo,hi=c.min(1),c.max(1);from shapely import box;cand=np.unique(CT.query(box(lo[:,0],lo[:,1],hi[:,0],hi[:,1]))[0]);cand=cand[np.isin(np.arange(len(cand)),CT.query(shapely.linestrings(c[cand][:,[0,1,2,0],:2]),predicate='intersects')[0])]
    if not len(cand):return v,f,uv
    keep=np.ones(len(f),bool);keep[cand]=False;T=np.concatenate([v[f[cand]],uv[f[cand]]],2)                        # soup: xyz+uv
    for _ in range(9):                                                                                             # halve the longest edge until small
        L=np.stack([np.linalg.norm(T[:,(i+1)%3,:3]-T[:,i,:3],axis=1) for i in range(3)],1);b=L.max(1)>1.
        if not b.any():break
        B=T[b];i=L[b].argmax(1);r=np.arange(len(B));p,q,o=B[r,i],B[r,(i+1)%3],B[r,(i+2)%3];m=(p+q)/2;T=np.concatenate([T[~b],np.stack([p,m,o],1),np.stack([m,q,o],1)])
    side=lambda P:(lambda h:np.isin(np.arange(len(P)),h[0][P[h[0],2]<LIM[h[1]]]))(CT.query(points(P[:,:2]),predicate='intersects'))
    for _ in range(14):                                                                                            # finer along the edge of the street, for a straight cut
        s_=np.stack([side(T[:,i,:3]) for i in range(3)],1).sum(1);L=np.stack([np.linalg.norm(T[:,(i+1)%3,:3]-T[:,i,:3],axis=1) for i in range(3)],1);b=(s_>0)&(s_<3)&(L.max(1)>.15)
        if not b.any():break
        B=T[b];i=L[b].argmax(1);r=np.arange(len(B));p,q,o=B[r,i],B[r,(i+1)%3],B[r,(i+2)%3];m=(p+q)/2;T=np.concatenate([T[~b],np.stack([p,m,o],1),np.stack([m,q,o],1)])
    g=T[:,:,:3].mean(1);hit=np.zeros(len(T),bool);i,j=CT.query(points(g[:,:2]),predicate='intersects');o_=g[i,2]<LIM[j];i,j=i[o_],j[o_];q=points(g[i,:2]);a=shapely.line_locate_point(LN[j],q);e=shapely.get_coordinates(shapely.line_interpolate_point(LN[j],a+1))-shapely.get_coordinates(shapely.line_interpolate_point(LN[j],np.maximum(a-1,0)));n_=np.cross(T[i,1,:3]-T[i,0,:3],T[i,2,:3]-T[i,0,:3])[:,:2]
    along=np.abs((n_*e).sum(1))<.5*np.linalg.norm(n_,axis=1)*np.linalg.norm(e,axis=1);hit[i[~along|(shapely.distance(LN[j],q)<.8)]]=True      # a wall beside the street stays
    T=T[~hit].reshape(-1,5);_,a,b=np.unique(np.round(T*[1e3,1e3,1e3,1e5,1e5]),axis=0,return_index=True,return_inverse=True);T=T[a];n=len(v)      # share corners again
    return np.concatenate([v,T[:,:3]]),np.concatenate([f[keep],n+b.reshape(-1,3)]),np.concatenate([uv,T[:,3:]])
SO=[(x[0],Polygon(np.reshape(x[4:],(-1,2))/10.).buffer(.9)) for x in json.load(open('public/data/solids.json'))]+[(x[0],LineString([x[1:3],x[3:5]]).buffer(.9)) for x in json.load(open('cache/goodwalls.json'))];ST_=STRtree([p for _,p in SO]);SH=np.array([h for h,_ in SO]);NS=len(json.load(open('public/data/solids.json')))
CUT=[]
def shards(v,f):
    """drop pieces that hang in the air without a solid building (solids.py) behind them"""
    _,w=np.unique(np.round(v,2),axis=0,return_inverse=True);w=w.ravel();g=w[f];n=w.max()+1;_,lab=connected_components(coo_matrix((np.ones(2*len(g)),(np.r_[g[:,0],g[:,1]],np.r_[g[:,1],g[:,2]])),(n,n)),directed=False);L=lab[g[:,0]];K=lab.max()+1
    ar=np.linalg.norm(np.cross(v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]),axis=1)/2;zmin=np.full(K,1e9);np.minimum.at(zmin,L,v[f][:,:,2].min(1))
    u=np.random.default_rng(1).dirichlet((1,1,1),16);c=np.einsum('sk,fkx->fsx',u,v[f]).reshape(-1,3);on=np.zeros(len(c),bool);sol=on.copy();i,j=ST_.query(points(c[:,:2]),predicate='intersects');on[i[c[i,2]<SH[j]+2]]=True;sol[i[j<NS]]=True;on,sol=on.reshape(len(f),-1).mean(1),sol.reshape(len(f),-1).mean(1)      # share of each triangle
    A=np.bincount(L,ar,K);O=np.bincount(L,ar*on,K);bad=(zmin>2.2)&(O<.5*A)|(np.bincount(L,ar*sol,K)<.4*A)                 # nor stands there without a house behind it
    return f[~bad[L]],round(float(A[bad].sum()))
SIDES=json.load(open('cache/sides.json'))
def close(k,v,f,uv):
    """side walls no photo shows: the picture of the front once more, same reading direction"""
    V,F,U=[v],[f],[uv];n0=len(v);miss=0;PC=pieces(v,f)
    for _,ax,ay,bx,by,px,py,ox,oy,l,h in (s for s in SIDES if s[0]==k):
        A,B,P,o=np.array([ax,ay]),np.array([bx,by]),np.array([px,py]),np.array([ox,oy]);d=(B-A)/np.hypot(*(B-A));n=np.array([-d[1],d[0]]);n=n if n@(v[:,:2].mean(0)*0+RT.data[RT.query((A+B)/2)[1]]-(A+B)/2)>0 else -n
        c=corners(v,PC,A,B,h)
        if c is None:miss+=1;continue
        R=np.array([-n[1],n[0]]);c=c if R@d>0 else [c[2],c[3],c[0],c[1]];w=min(1.,l/np.hypot(*(B-A)));ul,uh=uv[c[0]],uv[c[1]];rl,rh=ul+(uv[c[2]]-ul)*w,uh+(uv[c[3]]-uh)*w
        b=P-n*l;r=np.array([-o[1],o[0]]);L_,R_=(P,b) if (b-P)@r>0 else (b,P);z0,z1=v[c[0],2],v[c[1],2];q=o*.03
        V.append(np.array([[*(L_+q),z0],[*(L_+q),z1],[*(R_+q),z0],[*(R_+q),z1]]));U.append(np.array([ul,uh,rl,rh]));F.append(np.array([[0,2,1],[1,2,3]])+n0);n0+=4
    return np.concatenate(V[1:]or[v[:0]]),np.concatenate(F[1:]or[f[:0]+n0*0])-len(v)*(len(F)>1),np.concatenate(U[1:]or[uv[:0]]),miss
BL=STRtree([Polygon(np.reshape(b[1:],(-1,2))/10.).buffer(0) for b in json.load(open('public/data/buildings.json'))])
def replaced(k):
    """map buildings that photo fronts of a section without panoramas stand for: in front of the measured wall, or mostly right behind it"""
    F=[];D=[]
    for c_,d_,n_,u0_,_z,g_,mk in shown(k):
        p=dict(c=c_,d=d_,n=n_,u0=u0_,g=g_);u=np.flatnonzero(mk.any(1))
        if not len(u) or mk.sum()*p['g']**2<12:continue
        A,B=(p['c']+p['d']*(p['u0']+x*p['g']) for x in(u[0],u[-1]+1));_,i=RT.query((A+B)/2);w=r[i]-(A+B)/2;l=np.hypot(*w)
        if p['n']@w<.5*l or l>45:continue
        F.append(Polygon([A,B,B+w,A+w]));D.append(Polygon([A,B,B-p['n']*12,A-p['n']*12]))
    if not F:return []
    F,D=unary_union([x.buffer(0) for x in F]),unary_union([x.buffer(0) for x in D]);return [int(q) for q in BL.query(F.union(D)) if F.intersection(g:=BL.geometries[q]).area>.08*g.area or D.intersection(g).area>.25*g.area]
def one(k):
    d=f'cache/chunk/{k}'
    if not os.path.exists(d+'/things.json'):return None
    o=f'public/data/c/{k}';z=os.path.exists(d+'/relief.npz');m=np.load(d+('/relief.npz' if z else '/mesh.npz'));T_=d+('/relief.png' if z else '/tex.png');v,f,uv=m['v'].astype('f8'),m['f'].astype('i8'),m['uv'];sv,sf,su,ms=close(k,v,f,uv) if z else (v[:0],f[:0],uv[:0],0);ms and print(k,'fronts not found',ms)
    v,f,uv=carve(v,f,uv);f,cut=shards(v,f);f=f if len(f) else np.zeros((1,3),int)
    if len(sf):sv,sf,su=carve(sv,sf,su)
    u_,sf=np.unique(sf,return_inverse=True);sv,su,sf=sv[u_],su[u_],sf.reshape(-1,3)                       # invented sides come last: world.js can show them in grey
    u_,f=np.unique(f,return_inverse=True);v,uv,f=np.r_[v[u_],sv],np.r_[uv[u_],su],np.r_[f.reshape(-1,3),sf+len(u_)];_,i=RT.query(v[:,:2]);v[:,2]+=lift[i]
    if not os.path.exists(o+'_h.webp') or os.path.getmtime(o+'_t.webp')<os.path.getmtime(T_):
        t=cv2.imread(T_);z and cv2.imwrite(o+'_x.webp',t,W+[78]);t=cv2.resize(t,(2048,2048),interpolation=cv2.INTER_AREA) if z else t;cv2.imwrite(o+'_t.webp',t,W+[80]);cv2.imwrite(o+'_s.webp',cv2.resize(t,(512,512),interpolation=cv2.INTER_AREA),W+[78])
        g=cv2.imread(d+'/ground.png',-1);al=cv2.GaussianBlur(cv2.dilate(g[...,3],np.ones((99,99))),(51,51),0);g[...,3]=np.maximum(al,0);cv2.imwrite(o+'_g.webp',cv2.resize(g,(2000,1600),interpolation=cv2.INTER_AREA),W+[82]);cv2.imwrite(o+'_h.webp',cv2.resize(g,(500,400),interpolation=cv2.INTER_AREA),W+[80])
    wide=len(v)>65535;open(o+'.bin','wb').write(struct.pack('<3I6f',len(v),len(f),wide,*(lo:=v.min(0)),*(st:=(np.ptp(v,0)+1e-6)/65535))+np.pad(np.round((v-lo)/st).clip(0,65535).astype('<u2').ravel(),(0,len(v)%2)).tobytes()+np.clip(np.stack([uv[:,0],1-uv[:,1]],1)*65535,0,65535).astype('<u2').tobytes()+f.astype('<u4' if wide else '<u2').tobytes())
    segs=[]
    for c_,d_,n_,u0_,_z,g_,mk in shown(k):
        p=dict(c=c_,d=d_,u0=u0_,g=g_);on=np.r_[0,(mk[:,2:7].sum(1)>=3).astype(int),0];e=np.diff(on);
        for a,b in zip(np.where(e==1)[0],np.where(e==-1)[0]):
            if b-a<3:continue
            A,B=p['c']+p['d']*(p['u0']+a*p['g']),p['c']+p['d']*(p['u0']+b*p['g'])
            q=np.linspace(A,B,12);dd,_=RT.query(q)
            if dd.min()<5.5:continue                                                       # never block the driven line
            g_=LineString([A,B]);
            for i in CT.query(g_):g_=g_.difference(CAR[i])
            for l in getattr(g_,'geoms',[g_]):
                if l.length>.6:segs.append([round(float(x),2)for x in(*l.coords[0],*l.coords[-1])])
    CUT.append(cut);return k,dict(a=P[k]['a'],segs=segs,**({'x':1} if z else {}),**({'e':len(sv)} if len(sv) else {}),**({'skip':replaced(k)} if 'dash' in P[k] else {})),json.load(open(d+'/things.json'))
R=[x for x in pmap(one,[k for k,c in enumerate(P) if c],8) if x];json.dump({k:c for k,c,_ in R},open('public/data/chunks.json','w'),separators=(',',':'))
T,L=[],[]
for _,_,t in R:
    T+=[x[:4] for x in t['trees'] if all(math.hypot(x[0]-y[0],x[1]-y[1])>2.5 for y in T)];L+=[x for x in t['lamps'] if all(math.hypot(x[0]-y[0],x[1]-y[1])>7 for y in L)]
def rnd(z):return [[round(v,2) for v in x] for x in z]
json.dump(dict(trees=rnd(T),lamps=rnd(L)),open('cache/things.json','w'));w=json.load(open('public/data/world.json'));w['trees']=rnd(T);w['lamps']=rnd(L);json.dump(w,open('public/data/world.json','w'),separators=(',',':'),ensure_ascii=False)
print('loose shards removed m2',sum(CUT),'chunks',len(R),'trees',len(T),'lamps',len(L),'segs',sum(len(c['segs'])for _,c,_ in R),'MB',sum(os.path.getsize('public/data/c/'+f)for f in os.listdir('public/data/c'))>>20)
# generic textures
for a,b in(('asphalt_01','asphalt'),('gravel_road','dirt'),('sparse_grass','grass')):
    if not os.path.exists(f'public/tex/{b}.webp'):cv2.imwrite(f'public/tex/{b}.webp',cv2.imread(f'cache/ph/{a}/Diffuse.jpg'),W+[82])
    if b=='asphalt':cv2.imwrite(f'public/tex/{b}_n.webp',cv2.imread(f'cache/ph/{a}/nor_gl.jpg'),W+[85])
import shutil;shutil.copy('cache/ph/kloofendal_48d_partly_cloudy_puresky/sky.hdr','public/tex/sky.hdr')
