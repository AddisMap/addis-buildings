"""Fuse depth -> mesh -> texture for one 48 m route chunk. Output cache/chunk/<k>/{mesh.npz,tex.png,ground.png}. Usage: chunk.py [walls] k [k..]"""
from views import *
from plan import frame,CH
import open3d as o3d,xatlas,mapbox_earcut as earcut
from scipy import ndimage as ndi
Zf=np.load('cache/sfm.npz');PL=json.load(open('cache/plan.json'));r,tan=frame();RT=cKDTree(r)
N=len(r);nrm=np.stack([tan[:,1],-tan[:,0]],1)
# camera-car outline (row per column at 1024x512), read off per-sequence median panoramas; two mounts of the same car
EGO=dict(a=([0,60,90,130,200,250,300,330,365,420,540,590,610,668,674,700,760,820,870,910,940,965,985,1024],[47,48,62,85,112,122,124,130,134,130,136,158,158,158,178,188,190,182,165,140,105,70,52,47]),
         b=([0,70,100,160,250,320,385,400,440,540,575,598,636,642,680,750,820,880,930,960,985,1024],[85,86,98,112,115,109,108,92,90,91,113,123,123,145,165,170,165,145,115,95,87,85]))
SEQ={i['id']:i['sequence'] for i in load_images() if i['pano']}
def ego_mask(i,shape=(512,1024)):
    if i not in SEQ:return np.zeros(shape,bool)           # drive.py has marked the car already
    x,y=EGO['a' if SEQ[i][:4] in('d4th','hn6G') else 'b'];return np.arange(shape[0])[:,None]>=np.interp(np.arange(shape[1]),x,y)[None]+230-7
TEX=2048;VOX=.16;VIEW=60.;NEAR=2.2                 # relief.py bakes with other values
def tone(img):
    """middle brightness around the horizon; empty parts of a normal photo do not count"""
    x=img[1100:1700:4,::8];return float(np.median(x[x.max(-1)>0]))
def align(c):
    a=PL['align'][str(c)];R=np.eye(3);co,si=math.cos(a['th']),math.sin(a['th']);R[:2,:2]=[[co,-si],[si,co]];o=np.array([*a['o'],0]);return R,o,np.array([*a['sh'],0])
def st(p):
    """world xy -> (s index, signed right offset)"""
    _,i=RT.query(p[:,:2]);return i,((p[:,:2]-r[i])*nrm[i]).sum(1)
def ds(i,a): return (i-a+N//2)%N-N//2
def load_dash(k):
    """section without panoramas: normal photos and points placed by drive.py"""
    z=np.load(f"cache/dash/{PL['chunks'][k]['dash']}/world.npz");a=k*CH;cams=[];pt=[]
    for n in np.flatnonzero(z['k']==k):
        A,B=z['A'][n],z['B'][n];Q=A/np.cbrt(np.linalg.det(A));p=(z['pts'][z['pm']==z['m'][n]] if 'pm' in z else z['pts'])@A.T+B;i,t=st(p);pt.append(p[(np.abs(ds(i,a+CH//2))<CH/2+60)&(np.abs(t)<90)])
        cams+=[dict(id=str(z['id'][j]),R=z['R'][j]@Q.T,C=A@z['C'][j]+B,d=np.load(f),low=.7) for j in np.flatnonzero(z['use'][n]) if os.path.exists(f:=f"cache/depth/{z['id'][j]}.npz")]
    return a,cams,np.concatenate(pt)
def load(k):
    if 'dash' in PL['chunks'][k]:return load_dash(k)
    ch=PL['chunks'][k];A,o,sh=align(ch['c']);ids=Zf['id'];cams=[]
    for j in ch['cams']:
        f=f'cache/depth/{ids[j]}.npz'
        if not os.path.exists(f):continue
        cams.append(dict(id=str(ids[j]),R=Zf['R'][j]@A.T,C=A@(Zf['C'][j]-o)+o+sh,d=np.load(f)))
    p=Zf['pts'][Zf['pc']==ch['c']];p=(p-o)@A.T+o+sh
    return ch['a'],cams,p
def vote(p,cams,far=60):
    """majority label of 3D points over the cameras"""
    H=np.zeros((len(p),19),'f4')
    for c in cams:
        X=(p-c['C'])@c['R'].T;L=c['d']['L'];u,w=pano_uv(X,L.shape[1],L.shape[0]);l=L[np.clip(np.rint(w).astype(int),0,L.shape[0]-1),np.rint(u).astype(int)%L.shape[1]];d=np.linalg.norm(X,axis=1)
        H[np.arange(len(p)),l]+=(d<far)/(d+5)
    if 'low' in cams[0]:H[:,CAR[0]]*=1e-3                  # normal photos: also stands for "not in the picture"
    return H.argmax(1)
def square(mask,g):
    """ragged wall mask -> plain rectangles down to the ground, one per stretch of similar height; mostly empty stretches go"""
    from solids import runs
    top=np.where(mask.any(1),mask.shape[1]-mask[:,::-1].argmax(1),0)*g;out=np.zeros_like(mask)
    for a,b,h in runs(top,g):
        z=int(h/g);q=mask[a:b,:z];r=q[q.any(1)];lo=int(np.median(r.argmax(1))) if len(r) else 0
        if h<4:out[a:b]|=mask[a:b]
        elif q[:,lo:].mean()>=.4 and len(e:=np.flatnonzero(q[:,lo:].mean(1)>=.5)):out[a+e[0]:a+e[-1]+1,:z]=True      # without loose ends, they would stick out into the street
    return out
def planes(V,Nn,G,a,cams,sfm):
    """vertical building planes -> list of (origin2, dir2, normal2, umin, mask) with hole-free wall masks"""
    pc=o3d.geometry.PointCloud(o3d.utility.Vector3dVector(V));pc.normals=o3d.utility.Vector3dVector(Nn);pc=pc.voxel_down_sample(.35)
    sp=o3d.geometry.PointCloud(o3d.utility.Vector3dVector(sfm.astype(float)));sp,_=sp.remove_radius_outlier(5,1.5);sp.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(2.,20))
    P=np.r_[np.asarray(pc.points),np.asarray(sp.points)];Q=np.r_[np.asarray(pc.normals),np.asarray(sp.normals)];l=vote(P,cams);ok=np.isin(l,(2,3))&(np.abs(Q[:,2])<.5);P,Q=P[ok],Q[ok];Q=Q[:,:2]/(np.linalg.norm(Q[:,:2],axis=1)[:,None]+1e-9)
    o_=np.lexsort(np.round(P,1).T);P,Q=P[o_],Q[o_]                                                              # the fusion returns its points in random order: same walls on every build
    rng=np.random.default_rng(1);out=[];free=np.ones(len(P),bool);C0=np.mean([c['C'][:2]for c in cams],0)
    for _ in range(60):
        ix=np.where(free)[0]
        if len(ix)<120:break
        p,q=P[ix,:2],Q[ix];best=(0,)
        for j in rng.integers(0,len(ix),600):
            dp=p-p[j];m=(np.abs(dp@q[j])<.3)&(np.abs(q@q[j])>.8)&(np.abs(dp@np.array([-q[j][1],q[j][0]]))<22);n_=m.sum()
            if n_>best[0]:best=(n_,m)
        if best[0]<110:break
        m=best[1]
        for _k in range(3):
            c=p[m].mean(0);w=np.linalg.svd(p[m]-c,full_matrices=False)[2];d,n=w[0],w[1];m=(np.abs((p-c)@n)<.35)&(np.abs(q@n)>.7)&(np.abs((p-c)@d)<30)
            if m.sum()<80:break
        if m.sum()<80:free[ix[best[1]]]=False;continue
        S2=sfm[:,:2]-c;sel=(np.abs(S2@n)<.6)&(np.abs(S2@d)<25)                          # SfM points are cm-accurate: lock offset and yaw to them
        if sel.sum()>60:
            for tol in(.6,.3,.2):
                e=S2@n;sel=(np.abs(e-np.median(e[sel]))<tol)&(np.abs(S2@d)<25);A_=np.stack([np.ones(sel.sum()),(S2@d)[sel]],1);w_=1/(1+((e[sel]-np.median(e[sel]))/.1)**2);co=np.linalg.solve((A_*w_[:,None]).T@A_+np.diag([1e-6,40.]),(A_*w_[:,None]).T@e[sel])
                if abs(co[1])<.12:c=c+n*co[0];d=(d+n*co[1])/np.hypot(1,co[1]);n=np.array([-d[1],d[0]]);S2=sfm[:,:2]-c
        near=(np.abs((P[:,:2]-c)@n)<.75)&(np.abs((P[:,:2]-c)@d)<32);u=(P[near,:2]-c)@d;gz=G(ds(st(c[None])[0],a),st(c[None])[1])[0];z=P[near,2]-gz
        g=.3;u0=u.min()-1.5;mask=np.zeros((int((u.max()-u0+1.5)/g)+1,int(75/g)),bool);zi=(z/g).astype(int);e=(zi>=0)&(zi<mask.shape[1]);mask[((u-u0)/g).astype(int)[e],zi[e]]=True
        mask=ndi.binary_closing(np.pad(mask,8),np.ones((3,3)),4)[8:-8,8:-8];mask=ndi.binary_opening(mask,np.ones((3,3)),2);lb,k=ndi.label(mask)
        for i in range(1,k+1):
            if (lb==i).sum()*g*g<9:mask[lb==i]=False
        h=ndi.binary_fill_holes(mask)&~mask;lb,k=ndi.label(h)
        for i in range(1,k+1):
            if (lb==i).sum()*g*g<30:mask[lb==i]=True
        mask=square(mask,g);U=np.arange(len(mask))*g+u0                                                    # cells already explained by an earlier, roughly parallel wall are not duplicated
        for c2,d2,n2,u2,gz2,g2,mk2 in out:
            if abs(n2@n)<.8:continue
            q2=c+U[:,None]*d-c2;w2=((q2@d2-u2)/g2).astype(int);e2=(np.abs(q2@n2)<1.7)&(w2>=0)&(w2<len(mk2))
            mask[e2]&=~ndi.binary_dilation(mk2,iterations=4)[w2[e2]]
        mask=ndi.binary_opening(mask,np.ones((3,3)),2)
        for i in range(len(mask)):
            z_=np.where(mask[i])[0]
            if len(z_) and z_[0]*g<3.2:mask[i,:z_[0]+1]=True
        free[ix[m]]=False
        if mask.sum()*g*g<12:continue
        free&=~((np.abs((P[:,:2]-c)@n)<1.3)&(np.abs((P[:,:2]-c)@d)<32)&(np.abs(Q@n)>.7))
        if (C0-c)@n<0:n=-n
        out.append((c,d,n,u0,gz,g,mask))
    return out
def plane_mesh(pl):
    V,F_=[],[];k=0
    for c,d,n,u0,gz,g,mask in pl:
        cs,hr=cv2.findContours(cv2.resize(mask.astype('u1'),None,fx=2,fy=2,interpolation=0),cv2.RETR_CCOMP,cv2.CHAIN_APPROX_SIMPLE)
        for i,ct in enumerate(cs):
            if hr[0][i][3]>=0:continue
            rings=[ct];j=hr[0][i][2]
            while j>=0:rings.append(cs[j]);j=hr[0][j][0]
            rings=[cv2.approxPolyDP(x,1.5,True)[:,0].astype('f8') for x in rings];rings=[x for x in rings if len(x)>=3]
            if not rings:continue
            q=np.concatenate(rings);t=earcut.triangulate_float64(q,np.cumsum([len(x)for x in rings]).astype('u4')).reshape(-1,3)
            if not len(t):continue
            q=np.stack([u0+(q[:,1]+.5)/2*g,(q[:,0]+.5)/2*g-.15],1);v=np.c_[c+q[:,:1]*d,gz+q[:,1]]
            f=np.cross(v[t[:,1]]-v[t[:,0]],v[t[:,2]]-v[t[:,0]])@np.array([*n,0]);t=np.where((f<0)[:,None],t[:,::-1],t);V.append(v);F_.append(t+k);k+=len(v)
    return (np.concatenate(V),np.concatenate(F_)) if V else (np.zeros((0,3)),np.zeros((0,3),int))
def ground(a,cams,p):
    """ground height z(s,t)=c0+c1 s+c2 t+c3 t^2 fitted on points voted road/sidewalk by the label maps"""
    i,t=st(p);s=ds(i,a);m=(s>-25)&(s<CH+25)&(np.abs(t)<30);p,s,t=p[m],s[m],t[m];cz=np.median([c['C'][2]for c in cams])
    v=np.zeros(len(p));n=np.zeros(len(p))
    for c in cams[::2]:
        X=(p-c['C'])@c['R'].T;L=c['d']['L'];u,w=pano_uv(X,L.shape[1],L.shape[0]);l=L[np.clip(np.rint(w).astype(int),0,L.shape[0]-1),np.rint(u).astype(int)%L.shape[1]]
        q=np.linalg.norm(X,axis=1)<30;v+=q&np.isin(l,(0,1,9));n+=q&(('low' not in c)|(l!=CAR[0]))
    g=(v>.6*n)&(n>0)&(p[:,2]<cz-cams[0].get('low',1.2))&(p[:,2]>cz-4.5);s,t,zz=s[g]/50.,t[g]/20.,p[g,2]
    B=lambda s,t:np.stack([np.ones_like(s),s,t,t*t],1)
    M_=B(s,t);w=np.ones(len(s));x=np.array([cz-2.,0,0,0])
    for _ in range(12):
        x=np.linalg.solve((M_*w[:,None]).T@M_+np.diag([1e-3,2,2,8.]),(M_*w[:,None]).T@zz+np.diag([1e-3,2,2,8.])@[cz-2.,0,0,0]);e=zz-M_@x;w=1/(1+(e/.12)**2)**2
    print('ground',len(s),x.round(3),'cam h',round(cz-x[0],2));return lambda s,t:B(np.asarray(s)/50.,np.clip(t,-34,34)/20.)@x
PLN=[];WALLS=False
def fuse(a,cams,G,p):
    c_=o3d.core;vol=o3d.t.geometry.VoxelBlockGrid(('tsdf','weight'),(c_.float32,c_.float32),((1),(1)),VOX,8,60000);n=385;f=F*n/SZ   # legacy ScalableTSDFVolume yields empty meshes in open3d 0.20
    K=c_.Tensor([[f,0,n/2-.5],[0,f,n/2-.5],[0,0,1.]]);g=(np.stack(np.meshgrid(np.arange(n),np.arange(n)),-1)+.5-n/2)/f;ray=np.concatenate([g,np.ones((n,n,1))],-1)
    for c in cams:
        for y in(int(x[1:]) for x in c['d'].files if x[0]=='d'):
            d=np.nan_to_num(c['d'][f'd{y}'].astype('f4'),nan=99.);V=viewR(y);dirs=ray@V;L=c['d']['L'];u,v=pano_uv(dirs,L.shape[1],L.shape[0])
            l=L[np.clip(np.rint(v).astype(int),0,L.shape[0]-1),np.rint(u).astype(int)%L.shape[1]]
            W=(dirs*d[...,None])@c['R']+c['C'];i,t=st(W.reshape(-1,3));gz=G(ds(i,a),t).reshape(n,n);t=t.reshape(n,n);h=W[...,2]-gz
            bad=np.isin(l,(5,6,7,*PEOPLE,*CAR))|ego_mask(c['id'],L.shape)[np.clip(np.rint(v).astype(int),0,L.shape[0]-1),np.rint(u).astype(int)%L.shape[1]];bad=cv2.dilate(bad.astype('u1'),np.ones((5,5)))>0
            e=np.abs(cv2.Laplacian(np.log(d),cv2.CV_32F))>.25                                   # flying pixels at depth edges
            keep=np.isin(l,(1,2,3,4,8,9))&~bad&~e&(h>.25)&(d<48)&~((l==8)&(t>-24)&(t<9)&(np.abs(t)<24))
            if keep.sum()<50:continue
            D=o3d.t.geometry.Image(c_.Tensor(np.ascontiguousarray(np.where(keep,d,0).astype('f4'))));E=c_.Tensor(np.block([[V@c['R'],(-V@c['R']@c['C'])[:,None]],[np.zeros((1,3)),1]]))
            try:bl=vol.compute_unique_block_coordinates(D,K,E,1.,60.,4.4)
            except RuntimeError as e_:
                if 'No block is touched' in str(e_):continue             # a view with only stray pixels
                raise
            vol.integrate(bl,D,K,E,1.,60.,4.4)
    m=vol.extract_triangle_mesh(2.).to_legacy();v=np.asarray(m.vertices);i,t=st(v);s=ds(i,a);ok=(s>=-1)&(s<=CH)&(np.abs(t)<62);m.remove_vertices_by_mask(~ok)
    m.remove_unreferenced_vertices();m.compute_vertex_normals();i,t=st(p);s=ds(i,a);near=(s>-3)&(s<CH+3)&(np.abs(t)<62);q=p[near];gz=G(s[near],t[near]);q=q[(q[:,2]>gz+.3)&(q[:,2]<gz+70)]
    pl=planes(np.asarray(m.vertices),np.asarray(m.vertex_normals),G,a,cams,q);print('planes',len(pl),'area',round(sum(x[6].sum()*x[5]**2 for x in pl)))
    PLN[:]=pl
    m=m.filter_smooth_taubin(8);v=np.asarray(m.vertices);kill=np.zeros(len(v),bool)
    for c,d,n,u0,gz,g,mask in pl:                                       # mesh explained by a plane (+-1 m) is replaced by the clean wall
        mk=ndi.binary_dilation(mask,iterations=3);u=(((v[:,:2]-c)@d-u0)/g).astype(int);w=((v[:,2]-gz)/g).astype(int);e=(np.abs((v[:,:2]-c)@n)<1.1)&(u>=0)&(u<mk.shape[0])&(w>=-2)&(w<mk.shape[1]);kill[e]|=mk[u[e],np.maximum(w[e],0)]
    m.remove_vertices_by_mask(kill);lab,cnt,ar=m.cluster_connected_triangles();lab,ar=np.asarray(lab),np.asarray(ar)
    if len(lab):m.remove_triangles_by_mask(ar[lab]<14)
    m.remove_unreferenced_vertices();print('rest tris',len(m.triangles));m=m.simplify_quadric_decimation(14000,boundary_weight=3);m.remove_degenerate_triangles();m.remove_unreferenced_vertices()
    v,f=plane_mesh(pl);i,t=st(v);print('wall tris',len(f))
    return o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.r_[np.asarray(m.vertices),v]),o3d.utility.Vector3iVector(np.r_[np.asarray(m.triangles),f+len(m.vertices)].astype('i4')))
def bake(m,cams):
    V=np.asarray(m.vertices);T=np.asarray(m.triangles).astype('u4')
    at=xatlas.Atlas();at.add_mesh(V.astype('f4'),T);co=xatlas.ChartOptions();co.max_cost=8;co.max_iterations=1;po=xatlas.PackOptions();po.resolution=TEX;po.padding=2;po.bruteForce=False;at.generate(co,po)
    vm,F_,uv=at[0];print('atlas',at.width,at.height,'charts',at.chart_count,'util',round(at.utilization,2))
    P3=V[vm];sc=np.array([at.width,at.height])/max(at.width,at.height)*TEX;q=uv*sc                          # rasterise face ids
    pos=np.zeros((TEX,TEX,3),'f4');nor=np.zeros((TEX,TEX,3),'f4');cov=np.zeros((TEX,TEX),bool)
    fn=np.cross(P3[F_[:,1]]-P3[F_[:,0]],P3[F_[:,2]]-P3[F_[:,0]]);fn/=np.linalg.norm(fn,axis=1)[:,None]+1e-9
    for f,nn in zip(F_,fn):
        a,b,c=q[f];x0,y0=np.floor(q[f].min(0)-1).astype(int);x1,y1=np.ceil(q[f].max(0)+1).astype(int);x0,y0=max(x0,0),max(y0,0);x1,y1=min(x1,TEX),min(y1,TEX)
        X,Y=np.meshgrid(np.arange(x0,x1)+.5,np.arange(y0,y1)+.5);D=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
        if abs(D)<1e-9:continue
        l0=((b[1]-c[1])*(X-c[0])+(c[0]-b[0])*(Y-c[1]))/D;l1=((c[1]-a[1])*(X-c[0])+(a[0]-c[0])*(Y-c[1]))/D;l2=1-l0-l1
        e=1.2/max(1.,abs(D)**.5);M_=(l0>-e)&(l1>-e)&(l2>-e);w=np.stack([l0,l1,l2],-1)[M_]
        pos[y0:y1,x0:x1][M_]=w@P3[f];nor[y0:y1,x0:x1][M_]=nn;cov[y0:y1,x0:x1]|=M_
    p,nn=pos[cov],nor[cov];full=p;step=max(1,len(p)//2500000);p,nn=p[::step],nn[::step];sce=o3d.t.geometry.RaycastingScene();sce.add_triangles(o3d.core.Tensor(V.astype('f4')),o3d.core.Tensor(T))
    # few photos, each on a large patch: blending views of balconies and other relief gives double images
    n=len(p);Q=np.zeros((n,len(cams)),'f4');see=np.zeros((n,len(cams)),bool);CO=[]
    for k,c in enumerate(cams):
        dv=c['C'].astype('f4')-p;dist=np.linalg.norm(dv,axis=1);dv/=dist[:,None];cs=np.abs((dv*nn).sum(1));img=c['img'];Lm=c['bad'];X=(p-c['C'])@c['R'].T;u,v=pano_uv(X,img.shape[1],img.shape[0]);co_=np.zeros((n,3),'f4')
        for a_ in range(0,n,30000):co_[a_:a_+30000]=cv2.remap(img,u[a_:a_+30000].astype('f4')[None],v[a_:a_+30000].astype('f4')[None],cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)[0]*c['gain']
        CO.append(co_);b=Lm[np.clip((v/img.shape[0]*Lm.shape[0]).astype(int),0,Lm.shape[0]-1),(u/img.shape[1]*Lm.shape[1]).astype(int)%Lm.shape[1]]
        w=np.maximum(cs,.02)**1.5/(dist+4)**1.6*(1-b/255.)**2+1e-9;h=sce.test_occlusions(o3d.core.Tensor(np.concatenate([p+dv*NEAR,dv],1)),tfar=1e4).numpy();w[h]*=1e-4;Q[:,k]=w;see[:,k]=~h&(b<110)&(cs>.12)
    _,ce,cnt=np.unique(np.c_[np.floor(p/.6),np.rint(nn*1.5)].astype(int),axis=0,return_inverse=True,return_counts=True);ce=ce.ravel();mean=lambda x:np.bincount(ce,x)/cnt
    q=np.stack([mean(Q[:,k]) for k in range(len(cams))],1);q/=q.max(1,keepdims=True);P_=np.stack([mean(p[:,k]) for k in range(3)],1);A_=np.minimum(cnt/np.median(cnt),2)*.36
    tr=cKDTree(P_);N_=np.stack([mean(nn[:,k]) for k in range(3)],1);seen=np.stack([mean(see[:,k]) for k in range(len(cams))],1).max(1)>.6;mv=np.zeros_like(P_);todo=~seen&(np.abs(N_[:,2])<.3)
    al=np.stack([-N_[:,1],N_[:,0],0*N_[:,0]],1)/(np.hypot(N_[:,0],N_[:,1])[:,None]+1e-9)                       # wall no photo shows (trees, sky): repeat the windows next to it, a storey or a bay away
    for du,dz in sorted(((a*3.3,b*3.3) for a in range(-7,8) for b in range(-4,5) if a or b),key=lambda t:(abs(t[0])+1.5*abs(t[1]),t)):
        c_=np.flatnonzero(todo)
        if not len(c_):break
        t=P_[c_]+al[c_]*du;t[:,2]+=dz;d_,j=tr.query(t);g_=(d_<.5)&seen[j]&((N_[j]*N_[c_]).sum(1)>.9);mv[c_[g_]]=t[g_]-P_[c_[g_]];todo[c_[g_]]=False
    c_=np.flatnonzero(todo);g_=np.flatnonzero(seen&(np.abs(N_[:,2])<.3));lost=len(c_)
    if len(c_) and len(g_):j=g_[cKDTree(np.c_[P_[g_],N_[g_]*4]).query(np.c_[P_[c_],N_[c_]*4])[1]];mv[c_]=P_[j]-P_[c_]      # nothing similar around: nearest wall in sight
    print('hidden cells',int((~seen).sum()),'of',len(seen),'left',lost);A_=A_*np.where(seen,1,.05);p=p+mv[ce].astype('f4')
    cur=np.zeros(len(q));use=[]
    while len(use)<len(cams):                                                                                  # a further photo has to improve the picture as much as VIEW m2 of it
        ga=(A_[:,None]*np.maximum(q-cur[:,None],0)).sum(0);k=int(ga.argmax())
        if use and ga[k]<VIEW:break
        use.append(k);cur=np.maximum(cur,q[:,k])
    dd,ii=tr.query(P_,40,distance_upper_bound=3.);ok=ii<len(P_);ii[~ok]=0;S=(q[ii][:,:,use]*ok[...,None]).sum(1)/ok.sum(1)[:,None]*np.minimum(q[:,use],.3);lb=np.array(use)[S.argmax(1)]
    sf=np.stack([mean(see[:,k]) for k in range(len(cams))],1);pid=np.full(len(P_),-1);nw=0                      # walls: the one best photo, others only where something stands in its way
    for c,d,n_,u0,gz,g,mask in PLN:
        r_=P_[:,:2]-c;u=r_@d-u0;m=(np.abs(r_@n_)<.45)&(np.abs(N_[:,:2]@n_)>.9)&(u>-1)&(u<len(mask)*g+1)&(pid<0)
        if not m.any():continue
        parts=max(1,round(np.ptp(u[m])/22));e=((u-u[m].min())/(np.ptp(u[m])+1e-6)*parts).astype(int).clip(0,parts-1);pid[m]=nw+e[m];nw+=parts
    cc=np.stack([np.stack([mean(x[:,j]) for j in range(3)],1) for x in CO],1);cc[sf<.6]=np.nan;del CO            # what most photos agree on; a lamp or a leaf in front of the wall does not
    import warnings;warnings.simplefilter('ignore');dv=np.abs(cc-np.nanmedian(cc,1)[:,None]).max(2);odd=np.nan_to_num(np.clip((dv-14)/18,0,1))*((sf>.6).sum(1)>3)[:,None]
    for w_ in range(nw):
        c_=np.flatnonzero((pid==w_)&seen)
        while len(c_):
            v_=sf[c_]>.6;ar_=(A_[c_,None]*v_).sum(0);mo=(A_[c_,None]*v_*odd[c_]).sum(0)/(ar_+1e-9);gain=(A_[c_,None]*v_*np.sqrt(q[c_])*(1-.9*odd[c_])).sum(0)*np.exp(-6*(mo-mo[ar_>=.5*ar_.max()].min()).clip(0));k=int(gain.argmax())
            if not v_[:,k].any():break
            t_=v_[:,k]&((odd[c_,k]<.5)|(odd[c_[v_[:,k]],k].mean()>.3));t_=t_ if t_.any() else v_[:,k];lb[c_[t_]]=k;c_=c_[~t_]      # behind the lamp: next photo; balconies look different from everywhere, leave those
    nn8,near8=tr.query(P_,25,distance_upper_bound=1.7);near8[near8==len(P_)]=0                                  # specks take the photo of their surroundings, as far as it shows the spot
    for _ in range(3):
        V_=np.zeros((len(P_),len(cams)),'f4')
        for j in range(25):np.add.at(V_,(np.arange(len(P_)),lb[near8[:,j]]),np.isfinite(nn8[:,j])*((N_[near8[:,j]]*N_).sum(1)>.9))
        V_*=(sf>.6)|(~seen)[:,None];e=V_.max(1)>0;lb[e]=V_[e].argmax(1)
    use=sorted(set(lb.tolist()))
    if step>1:p=full;ce=tr.query(p,workers=4)[1];p=p+mv[ce].astype('f4');n=len(p)
    dd,ii=tr.query(p,4,workers=4);we=np.exp(-((dd-dd[:,:1])/.12)**2)+1e-12;col=np.zeros((n,3),'f4');sm=np.zeros(n,'f4')
    for k in use:
        c=cams[k];w=(we*(lb[ii]==k)).sum(1);ix=np.where(w>.01*we.sum(1))[0]
        for a in range(0,len(ix),30000):
            e=ix[a:a+30000];u,v=pano_uv((p[e]-c['C'])@c['R'].T,c['img'].shape[1],c['img'].shape[0]);col[e]+=cv2.remap(c['img'],u.astype('f4')[None],v.astype('f4')[None],cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)[0]*c['gain']*w[e][:,None];sm[e]+=w[e]
    col/=np.maximum(sm,1e-9)[:,None];print('photos used',len(use),'of',len(cams))
    out=np.zeros((TEX,TEX,3),'f4');out[cov]=col;_,(iy,ix)=__import__('scipy.ndimage',fromlist=['x']).distance_transform_edt(~cov,return_indices=True);out=out[iy,ix]
    return P3,F_,uv*sc/TEX,np.clip(out,0,255).astype('u1')
def ortho(a,cams,G,res=.03,W=(-34,26)):
    """ground texture in (s,t): median of masked views"""
    ns,nt=int(CH/res),int((W[1]-W[0])/res);s=np.arange(ns)*res;t=W[0]+(np.arange(nt)+.5)*res
    i=(a+np.floor(s).astype(int))%N;j=(i+1)%N;fr=(s%1)[:,None];c0=r[i]*(1-fr)+r[j]*fr;n0=nrm[i]*(1-fr)+nrm[j]*fr
    p=np.zeros((ns,nt,3));p[...,:2]=c0[:,None]+n0[:,None]*t[None,:,None];SS,TT=np.meshgrid(s,t,indexing='ij');p[...,2]=G(SS.ravel(),TT.ravel()).reshape(ns,nt)
    K=7;cw=np.zeros((ns,nt,K),'f4');cc=np.zeros((ns,nt,K,3),'u1')
    for c in cams:
        X=(p-c['C'])@c['R'].T;d=np.linalg.norm(X,axis=-1);img=c['img'];u,v=pano_uv(X,img.shape[1],img.shape[0]);b=cv2.remap(c['badg'],u/img.shape[1]*c['badg'].shape[1],v/img.shape[0]*c['badg'].shape[0],cv2.INTER_LINEAR)
        w=np.where((b<20)&(d<32),1/(d**2+4),0).astype('f4');col=np.clip(cv2.remap(img,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP)*c['gain'],0,255).astype('u1')
        k=cw.argmin(-1)[...,None];ok=w[...,None]>np.take_along_axis(cw,k,-1);np.put_along_axis(cw,k,np.where(ok,w[...,None],np.take_along_axis(cw,k,-1)),-1)
        np.put_along_axis(cc,k[...,None],np.where(ok[...,None],col[:,:,None],np.take_along_axis(cc,k[...,None],2)),2)
    lum=cc.astype('f4').sum(-1);w=cw/(cw.max(-1,keepdims=True)+1e-9);lum[cw==0]=np.nan
    import warnings;warnings.simplefilter('ignore');med=np.nan_to_num(np.nanpercentile(np.where(w>.12,lum,np.nan),68,-1));w=w**2*np.exp(-((np.nan_to_num(lum,nan=1e6)-med[...,None])/60)**2)*(cw>0);w+=1e-12*(cw>0)
    out=(cc*w[...,None]).sum(2)/np.maximum(w.sum(-1),1e-20)[...,None];return fill(out.astype('f4'),ndi.binary_erosion(cw.max(-1)>0,iterations=2))
def fill(im,ok):
    """push-pull hole filling"""
    lv=[(im*ok[...,None],ok.astype('f4'))]
    while min(lv[-1][1].shape)>4:lv.append(tuple(cv2.resize(x,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA) for x in lv[-1]))
    r=lv[-1][0]/np.maximum(lv[-1][1],1e-3)[...,None]
    for c,w in lv[::-1]:
        r=cv2.resize(r,w.shape[::-1],interpolation=cv2.INTER_LINEAR);e=np.minimum(1,w)[...,None];r=c/np.maximum(w,1e-3)[...,None]*e+r*(1-e)
    return np.dstack([np.clip(r,0,255),255*ok]).astype('u1')
def main(k):
    t0=time.time();a,cams,p=load(k);G=ground(a,cams,p);out=f'cache/chunk/{k}';os.makedirs(out,exist_ok=True)
    for c in cams:
        c['img']=cv2.imread(pano_path(c['id']));L=c['d']['L'];ego=c['ego']=ego_mask(c['id'],L.shape);b=np.isin(L,(SKY,5,6,7,8,*PEOPLE,*CAR)).astype('u1')*255;b=np.maximum(cv2.dilate(b,np.ones((5,5))),cv2.dilate((L==VEG).astype('u1')*255,np.ones((15,15))));c['bad']=cv2.GaussianBlur(b,(5,5),0)
        b=(~np.isin(L,(0,1,9))).astype('u1')*255;v_=cv2.dilate(np.isin(L,CAR).astype('u1')*255,np.ones((9,7)),anchor=(3,8));b=np.maximum(b,v_);b[(ego>0)|(np.arange(L.shape[0])[:,None]>L.shape[0]*.78)]=255;c['badg']=cv2.dilate(b,np.ones((7,7)));c['m']=tone(c['img'])
    gm=np.median([c['m']for c in cams])
    for c in cams:c['gain']=float(np.clip(gm/c['m'],.8,1.25))
    rd=np.median(np.concatenate([(c['img'][::8,::8]*c['gain'])[cv2.resize(((c['d']['L']==0)&(~c['ego'])).astype('u1'),(c['img'][::8,::8].shape[1],c['img'][::8,::8].shape[0]),interpolation=0)>0] for c in cams]),0)
    wb=np.clip((np.array([118.,120.,122.])/rd)**.8,.6,1.5);print('road',rd.round(),'wb',wb.round(2))
    for c in cams:c['gain']=c['gain']*wb.astype('f4')
    m=fuse(a,cams,G,p);print('fuse',round(time.time()-t0,1));P3,F_,uv,tex=bake(m,cams);print('bake',round(time.time()-t0,1));gr=cv2.imread(out+'/ground.png',-1) if WALLS else np.zeros((400,500,4),'u1') if 'low' in cams[0] else ortho(a,cams,G);print('ortho',round(time.time()-t0,1))
    i,t=st(P3);h=P3[:,2]-G(ds(i,a),t)
    np.savez_compressed(out+'/mesh.npz',v=np.c_[P3[:,:2],h],f=F_,uv=uv,zref=np.array([G(np.array([x]),np.array([0.]))[0] for x in(0,CH)]));cv2.imwrite(out+'/tex.png',tex);cv2.imwrite(out+'/ground.png',gr)
    import pickle;pickle.dump([dict(c=c,d=d,n=n,u0=u0,gz=gz,g=g,mask=np.packbits(mk),shape=mk.shape) for c,d,n,u0,gz,g,mk in PLN],open(out+'/planes.pkl','wb'));things(a,cams,p,G,out)
def things(a,cams,p,G,out):
    """street trees and lamp posts from labelled SfM points"""
    i,t=st(p);s=ds(i,a);k=(s>=0)&(s<CH)&(np.abs(t)<30);q=p[k];l=vote(q,cams);h=q[:,2]-G(s[k],t[k]);tk=t[k];T_,L_=[],[]
    for lab,lo,rad,mn,o in((8,1.6,2.6,14,T_),(5,2.2,1.4,6,L_)):
        m=(l==lab)&(h>lo)&(h<14)&(np.abs(tk)>3.2);P_,h_=q[m][:,:2],h[m]
        while len(P_)>mn:
            tr=cKDTree(P_);n=np.array([len(x)for x in tr.query_ball_point(P_,rad*.6)]);j=n.argmax()
            if n[j]<mn:break
            e=np.hypot(*(P_-P_[j]).T)<rad;c=np.median(P_[e],0);top=float(np.percentile(h_[e],95));_t=st(np.array([[*c,0.]]))[1][0]
            if lab==8:o.append([float(c[0]),float(c[1]),round(min(top*1.08,11),1),0 if -13<_t<-3 else 1+len(o)%3,float(_t)])
            elif top>4.5:o.append([float(c[0]),float(c[1]),round(max(top,7.5),1)])
            P_,h_=P_[~e],h_[~e]
    json.dump(dict(trees=T_,lamps=L_),open(out+'/things.json','w'));print('trees',len(T_),'lamps',len(L_))
if __name__=='__main__':
    WALLS='walls' in sys.argv;todo=[x for x in sys.argv[1:] if x!='walls']   # walls: keep the ground picture, which takes most of the time
    if todo[0]=='all':                                            # all part n : every chunk whose depth maps exist and that is not built yet
        ids=Zf['id'];todo=[k for k,c in enumerate(PL['chunks']) if c and k%int(todo[2])==int(todo[1]) and not os.path.exists(f'cache/chunk/{k}/things.json') and all(os.path.exists(f'cache/depth/{ids[j]}.npz') for j in c['cams'])]
        print('todo',todo)
    for k in todo:
        try: main(int(k))
        except Exception as e:
            import traceback;traceback.print_exc();print('FAILED',k)
