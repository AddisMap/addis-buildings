"""Fronts chunk.py found no plane for: take the outline from the map, measure place and height in the photos, hand it to relief.py as a wall.
Run after tidy.py, before relief.py. Adds to walls.pkl; outlines where the photos show open sky go to cache/gone.json (world.py and solids.py leave them out)."""
from chunk import *
import chunk,pickle,collections
from tidy import walls
from shapely.geometry import Polygon,LineString,Point
from shapely import STRtree
from concurrent.futures import ProcessPoolExecutor
HS=np.arange(1.,64,1.5)
def label(c,X):
    x=(X-c['C'])@c['R'].T;L=c['d']['L'];u,w=pano_uv(x,L.shape[1],L.shape[0]);return L[np.clip(np.rint(w).astype(int),0,L.shape[0]-1),np.rint(u).astype(int)%L.shape[1]],x
def reach(c,x):
    """measured distance along each ray / expected distance; nan where the depth map has nothing"""
    o=np.full(len(x),np.nan)
    for y in(int(n[1:]) for n in c['d'].files if n[0]=='d'):
        d=c['D'].get(y)
        if d is None:d=c['D'][y]=c['d'][f'd{y}'].astype('f4')
        q=x@viewR(y).T;n=len(d);z=np.maximum(q[:,2],1e-6);p=q[:,:2]/z[:,None]*F*n/SZ+n/2;e=(q[:,2]>1)&(p>1).all(1)&(p<n-2).all(1)&np.isnan(o);i=p[e].astype(int);o[e]=d[i[:,1],i[:,0]]/z[e]
    return o
def look(cams,G,a,A,d,n,U):
    """share of house / sky / tree per place along the front and height, and where the depth maps put what is seen there"""
    P=A+U[:,None]*d;i,t=st(P);z=G(ds(i,a),t);X=np.concatenate([np.c_[P,z+h] for h in HS]);V=np.zeros((3,len(X)));O=[]
    for c in cams:
        v=X-c['C'];e=np.hypot(v[:,0],v[:,1]);ok=(e<48)&(np.abs(v[:,:2]@n)/e>.3)
        if not ok.any():continue
        l,x=label(c,X[ok]);w=1/(e[ok]+6);j=np.flatnonzero(ok);V[0,j]+=w*np.isin(l,(2,3,4));V[1,j]+=w*(l==SKY);V[2,j]+=w*(l==VEG);b=np.isin(l,(2,3,4))&(j<4*len(U))
        if b.any():r_=reach(c,x[b]);g=~np.isnan(r_);p=c['C']+v[j[b][g]]*r_[g][:,None];O.append(np.c_[(p[:,:2]-A)@d,(p[:,:2]-A)@n])
    return V.reshape(3,len(HS),len(U)),np.concatenate(O) if O else np.zeros((0,2))
def line(O,L):
    """offset(u)=a+b*u of the surface most measurements agree on"""
    O=O[(O[:,0]>-3)&(O[:,0]<L+3)&(np.abs(O[:,1])<25)]
    if len(O)<30:return None
    c=np.arange(-25,25,.5);k=np.array([(np.abs(O[:,1]-x)<1.2).sum() for x in c]);a,b=c[k.argmax()],0.
    for _ in range(8):
        e=O[:,1]-a-b*O[:,0];m=np.abs(e)<1.5
        if m.sum()<20:return None
        M=np.c_[np.ones(m.sum()),O[m,0]];a,b=np.linalg.solve(M.T@M+np.diag([1e-6,20.]),M.T@O[m,1])
    return (a,b) if abs(b)<.4 and m.mean()>.28 else None
def height(V,hm=0):
    """top of what is not sky at each place; nan where only trees or too few photos see it"""
    B,S,T_=V;n=B+S+T_;h=np.full(B.shape[1],np.nan)
    for u in range(B.shape[1]):
        ok=n[:,u]>.02;b=(B[:,u]>S[:,u]+T_[:,u])&ok;s=(S[:,u]>B[:,u]+T_[:,u])&ok
        if not s.any() and b.any() and hm:h[u]=max(hm,HS[b].max()+.75);continue             # roof above the picture: as high as the map says, at least
        if not s.any() or not (b|s)[:12].any():continue
        q=[(b[:i].sum()+s[i:].sum(),-i) for i in range(len(HS)+1)];i=-max(q)[1];h[u]=0 if i==0 else HS[i-1]+.75
    return h
def one(k,jobs):
    a,cams,p=load(k);G=ground(a,cams,p);W=[];gone=[];dark=[]
    for c in cams:c['D']={}
    for A,B,n,j in jobs:                                              # j<0: the map has nothing here, look for a fence or a house all the same
        d=B-A;L=np.hypot(*d);d/=L;U=np.arange(.75,L,1.5);V,O=look(cams,G,a,A,d,n,U);hm=FP[j][0] if j>=0 else 0;h=height(V,hm);ok=~np.isnan(h);f=line(O,L);tag='-';off=np.median(O[:,1]) if len(O)>=40 else 0
        if j>=0 and (ok.mean()>=.4 and np.median(h[ok])<2 or off<-9 and np.percentile(O[:,1],80)<-5):gone.append((j,L));tag='not there'
        elif j>=0 and ok.mean()<.4 and len(O)<40:dark.append((j,L))
        if f is not None:
            A2=A+n*f[0];B2=A+d*L+n*(f[0]+f[1]*L);_,i=RT.query([A2,B2]);e=np.hypot(*(r[i]-np.array([A2,B2])).T);shift=f[0]+f[1]*L/2
            if 7.5<e.min()<45:
                d2=(B2-A2)/np.hypot(*(B2-A2));n2=np.array([-d2[1],d2[0]]);n2=n2 if n2@n>0 else -n2;V,O2=look(cams,G,a,A2,d2,n2,U);h=height(V,hm);ok=~np.isnan(h);fit=(np.abs(O2[:,1])<1.5).mean() if len(O2) else 0;tree=(V[2]>V[0]+V[1])[:3].mean()
                if ok.mean()>=(.35 if j>=0 else .7) and fit>(.28 if j>=0 else .5) and tree<.6 and (H:=float(np.percentile(h[ok],60)))>=2 and np.hypot(*(B2-A2))*H>12:
                    if H<5.3:H=min(H,4.)                                  # a fence; solids.py puts a house behind anything higher
                    tag=f'wall h{H:.0f} moved {shift:.1f}';i_,t_=st(A2[None]);W.append((fit*len(O2),shift,j,L,(A2,d2,n2,0.,float(G(ds(i_,a),t_)[0]),.25,np.ones((max(1,round(np.hypot(*(B2-A2))*4)),max(1,round(H*4))),bool))))
        i=int(RT.query((A+B)/2)[1]);print('FRONT',i,'R' if (A-r[i])@nrm[i]>0 else 'L','L%.0f'%L,'map %.0f'%FP[j][0] if j>=0 else 'none',tag,'| known %.2f points %d off %.1f'%(ok.mean(),len(O),off),flush=True)
    return k,W,gone,dark
FP=[]
def main():
    FP[:]=[(h,Polygon(c).buffer(0)) for h,c in json.load(open('cache/dropped.json'))]+[(x[0],Polygon(np.reshape(x[1:],(-1,2))/10).buffer(0)) for x in json.load(open('public/data/buildings.json'))]
    old='cache/gone.json';FP.extend((h,Polygon(c)) for h,c in (json.load(open(old)) if os.path.exists(old) else []))            # those left out last time are judged again
    FP[:]=[x for x in FP if x[0]>=3 and x[1].geom_type=='Polygon' and RT.query([x[1].centroid.x,x[1].centroid.y])[0]<120];T_=STRtree([x[1] for x in FP]);K=[k for k,c in enumerate(PL['chunks']) if c and os.path.exists(f'cache/chunk/{k}/walls0.pkl')]
    W0={k:pickle.load(open(f'cache/chunk/{k}/walls0.pkl','rb')) for k in K};S=[LineString([w[0]+w[1]*w[3],w[0]+w[1]*(w[3]+len(w[6])*w[5])]) for k in K for w in W0[k]];TS=STRtree(S)
    J=collections.defaultdict(list)
    for sd in(1,-1):
        run=None
        for s in [*range(0,N),None]:
            hit=None
            if s is not None and s//CH in W0:
                o=r[s]+nrm[s]*sd*7.5;e=r[s]+nrm[s]*sd*45;y=LineString([o,e]);b=(1e9,None)
                for j in T_.query(y,predicate='intersects'):
                    q=y.intersection(FP[j][1]);x=np.array(q.geoms[0].coords if hasattr(q,'geoms') else q.coords);x=x[np.hypot(*(x-o).T).argmin()];b=min(b,(float(np.hypot(*(x-o))),int(j),tuple(x)))
                w=min((Point(o).distance(y.intersection(S[j])) for j in TS.query(y,predicate='intersects')),default=1e9)
                if b[1] is not None and w>b[0]+10:hit=(b[1],s//CH,np.array(b[2]))
                elif b[1] is None and w>1e8:hit=(-1-s//24,s//CH,r[s]+nrm[s]*sd*20)
            if run and hit and run[0][:2]==hit[:2] and np.hypot(*(hit[2]-run[-1][2]))<3:
                q=np.array([x[2] for x in run]+[hit[2]]);l=q[-1]-q[0]
                if len(run)<4 or np.abs((q-q[0])@[-l[1],l[0]]).max()/np.hypot(*l)<.8:run.append(hit);continue      # still the same side of the house
            if run:
                A,B=run[0][2],run[-1][2]
                if np.hypot(*(B-A))>=4:
                    d=(B-A)/np.hypot(*(B-A));n=np.array([-d[1],d[0]]);q=r[RT.query((A+B)/2)[1]]-(A+B)/2;n=n if n@q>0 else -n
                    if n@q>.5*np.hypot(*q):J[run[0][1]].append((A,B,n,run[0][0]))
            run=[hit] if hit else None
    print('sections',len(J),'fronts',sum(map(len,J.values())),'m',round(sum(np.hypot(*(b-a)) for v in J.values() for a,b,*_ in v)));chunk.Zf={k:Zf[k] for k in('id','R','C','pts','pc')}
    with ProcessPoolExecutor(5) as p:R_=list(p.map(one,J,J.values()))
    G=collections.Counter();new=0;ln=lambda w:LineString([w[0],w[0]+w[1]*len(w[6])*.25]);al=[(l,w[2],w[6].shape[1]*w[5]) for l,w in zip(S,[w for k in K for w in W0[k]])]
    for _,shift,j,L,w,k in sorted(((*x,k) for k,W,*_ in R_ for x in W),key=lambda x:-x[0]):          # best measured first; nothing double, nothing right behind or before another wall
        l=ln(w);M=l.centroid;e=np.array(l.coords);h=w[6].shape[1]*.25;z=Polygon([*(e+w[2]*7),*(e-w[2]*7)[::-1]]);y=LineString([M,Point(r[RT.query([M.x,M.y])[1]])])
        if any(q.intersection(z).length>.25*min(l.length,q.length) or q.crosses(l) for q,_n,_h in al) or any(H>h-2 and y.crosses(q) for q,_n,H in al):continue
        al.append((l,w[2],h));W0[k].append(w);new+=l.length;print('NEW',int(RT.query([M.x,M.y])[1]),'h%.0f L%.0f moved %.0f'%(h,l.length,shift),'none' if j<0 else '')
        if j>=0 and (h<5 or abs(shift)>6):G[j]+=L
    seen=collections.Counter()                                          # metres of each outline the photos can judge
    for v in J.values():
        for A,B,_,j in v:seen[j]+=np.hypot(*(B-A))
    for _k,_w,gone,dark in R_:
        for j,L in gone:G[j]+=L
        for j,L in dark:seen[j]-=L
    for k in K:pickle.dump(W0[k],open(f'cache/chunk/{k}/walls.pkl','wb'))
    keep=[Point(x) for x in json.load(open('tools/keep.json'))]            # houses that do stand there, checked by eye in the photos
    g=[j for j in G if j>=0 and G[j]>4 and G[j]>=.5*seen[j] and not any(FP[j][1].contains(x) for x in keep)];json.dump([[FP[j][0],[list(x) for x in FP[j][1].exterior.coords[:-1]]] for j in g],open('cache/gone.json','w'));print('new fronts m',round(new),'outlines without a house',len(g))
if __name__=='__main__':
    U=np.zeros((3,len(HS),2));U[0,:8]=1;U[1,8:]=1;assert np.allclose(height(U),HS[7]+.75);x=np.random.default_rng(1);o=np.c_[x.random(400)*20,x.normal(5,.3,400)];o[:80,1]=x.random(80)*40-20;assert abs(line(o,20)[0]-5)<.4
    main()
