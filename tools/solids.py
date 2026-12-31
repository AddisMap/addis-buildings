"""Reconstructed fronts are thin sheets: give each one a solid building behind it -> public/data/solids.json [h, r,g,b, x,y,...(dm)]
Run after tidy.py and relief.py, before export.py (which drops loose shards that no solid supports)."""
from common import *
from plan import frame
from tidy import shown,pieces,corners
import cv2
from scipy.spatial import cKDTree
from scipy.ndimage import median_filter
from shapely.geometry import Polygon,LineString,Point
from shapely import STRtree,unary_union
DEPTH=12.
def runs(top,g):
    """split a wall's roof profile into stretches of similar height: [(from,to,height)] in cells"""
    t=median_filter(top,max(3,int(4/g)|1));out=[];a=0
    for i in range(1,len(t)+1):
        if i==len(t) or abs(t[i]-np.median(t[a:i]))>3:
            if (i-a)*g>=1:out.append([a,i,0.])
            a=i
    # slivers join their taller neighbour, so towers do not end in spikes
    k=0
    while k<len(out):
        a,b,_=out[k]
        if (b-a)*g<4 and len(out)>1:
            nb=[j for j in(k-1,k+1) if 0<=j<len(out) and (abs(out[j][1]-a)*g<2 or abs(out[j][0]-b)*g<2)]
            if nb:
                j=max(nb,key=lambda j:out[j][1]-out[j][0]);out[j][0]=min(out[j][0],a);out[j][1]=max(out[j][1],b);out.pop(k);k=0;continue
        k+=1
    return [(a,b,float(np.percentile(top[a:b][top[a:b]>0],90))) for a,b,_ in out if (top[a:b]>0).any()]
def skin(v,f,r,RT,rng):
    """photographed surface, flat or not -> 3 m strips on its street side where it is at least 5 m high; no filler block may stand there"""
    a,b,c=v[f[:,0]],v[f[:,1]],v[f[:,2]];n=np.cross(b-a,c-a);A=np.linalg.norm(n,axis=1)/2;ok=(np.abs(n[:,2])<.8*A)&(A>1e-6);a,b,c,A=a[ok],b[ok],c[ok],A[ok]
    if not len(A):return []
    i=rng.choice(len(A),int(A.sum()*8)+1,p=A/A.sum());u=rng.random((len(i),2));u=np.where(u.sum(1,keepdims=True)>1,1-u,u);p=a[i]+(b-a)[i]*u[:,:1]+(c-a)[i]*u[:,1:];p=p[p[:,2]>1]
    if not len(p):return []
    k,j=np.unique(np.floor(p[:,:2]),axis=0,return_inverse=True);j=j.ravel();z=np.unique(np.c_[j,np.floor(p[:,2])].astype(int),axis=0);n=np.bincount(j,minlength=len(k));m=np.stack([np.bincount(j,p[:,t])/n for t in(0,1)],1)[np.bincount(z[:,0],minlength=len(k))>=5]
    if not len(m):return []
    d,i=RT.query(m);q=(r[i]-m)/np.maximum(d,.1)[:,None];return [LineString([x+w*.35,x+w*3.]).buffer(.6) for x,w in zip(m,q)]
def apart(S,hand):
    """no two houses in the same place: the taller one stays, the lower one ends at its wall. S as in solids.json, hand: [(h,polygon)] of quads.py"""
    P=[Polygon(np.reshape(x[4:],(-1,2))/10.).buffer(0) for x in S]+[p for _,p in hand];h=[x[0] for x in S]+[a+3 for a,_ in hand];T=STRtree(P);rank={i:k for k,i in enumerate(sorted(range(len(P)),key=lambda i:(-h[i],-P[i].area)))};out=[]
    for i,x in enumerate(S):
        near=[P[j] for j in T.query(P[i],predicate='intersects') if rank[j]<rank[i]];q=P[i].difference(unary_union(near)) if near else P[i]
        for g in getattr(q,'geoms',[q]):
            if g.geom_type!='Polygon' or g.area<.5 or g.buffer(-.12).is_empty:continue
            c=np.array(g.exterior.coords)[:-1];c=c if g.exterior.is_ccw else c[::-1];out.append(x[:4]+(c*10).round().astype(int).ravel().tolist())
    return out
def main():
    r,_=frame();RT=cKDTree(r);w=json.load(open('public/data/world.json'))['roads'];CAR=[LineString(np.reshape(x['p'],(-1,2))).buffer(min(x['w'],8)/2+.8) for x in w if x['c'] not in('service','pedestrian') and not x['l']];CT=STRtree(CAR);nrm=np.stack([_[:,1],-_[:,0]],1);k_=np.r_[np.arange(0,len(r),6),0];route=unary_union([Polygon([r[a]+nrm[a]*-17,r[b]+nrm[b]*-17,r[b]+nrm[b]*9,r[a]+nrm[a]*9]).buffer(.3) for a,b in zip(k_,k_[1:])])   # both carriageways of the loop
    SK=[];rng=np.random.default_rng(1)
    F=[]                                                             # wall stretches
    for k in sorted(int(x) for x in os.listdir('cache/chunk') if os.path.exists(f'cache/chunk/{x}/things.json')):
        z=f'cache/chunk/{k}/relief';z,g_=(np.load(z+'.npz'),z+'.png') if os.path.exists(z+'.npz') else (np.load(f'cache/chunk/{k}/mesh.npz'),f'cache/chunk/{k}/tex.png');tx=cv2.resize(cv2.imread(g_),(512,512),interpolation=cv2.INTER_AREA)[...,::-1];v=z['v'];T=z['uv'];PC=pieces(v,z['f']);SK+=skin(v,z['f'],r,RT,rng)
        for c_,d_,n_,u0_,_z,g,mk in shown(k):
            p=dict(c=c_,d=d_,n=n_,u0=u0_);top=np.where(mk.any(1),mk.shape[1]-mk[:,::-1].argmax(1),0)*g
            for a,b,h in runs(top,g):
                if h<2.6 or (b-a)*g<2:continue
                q_=mk[a:b,:max(1,int(h/g))];lo=int(np.median(q_[q_.any(1)].argmax(1)));fill=q_[:,lo:].mean();low=lo*g      # trees may hide the lower floors
                A,B=p['c']+p['d']*(p['u0']+a*g),p['c']+p['d']*(p['u0']+b*g);M=(A+B)/2;ds,i=RT.query(M);q=(r[i]-M)/max(ds,.1);c=corners(v,PC,p['c']+p['d']*p['u0'],p['c']+p['d']*(p['u0']+len(mk)*g),mk.shape[1]*g)
                if c:e=np.random.default_rng(1).random((400,2));uv=T[c[0]]+(T[c[2]]-T[c[0]])*e[:,:1]+(T[c[1]]-T[c[0]])*e[:,1:];c=np.median(tx[(uv[:,1]*511).astype(int),(uv[:,0]*511).astype(int)],0)          # colour of the photo
                else:c=np.array([125,122,118.])
                F.append(dict(k=k,A=A,B=B,n=p['n'],d=p['d'],h=h,fill=fill,low=low,s=int(i),side=float(np.sign((M-r[i])@nrm[i])),c=np.clip(c,45,215),dist=ds,face=float(p['n']@q),L=(b-a)*g))
    out=[];front=[];seg=[LineString([f['A'],f['B']]) for f in F];ST=STRtree(seg)
    behind=lambda f,g:f is not None and ((g['A']+g['B']-f['A']-f['B'])@f['n'])/2<-.6                    # g stands behind f: a tower over the low front of the same house, say
    def put(P,h,c,thin=1.2,own=None):
        P=P.difference(route);near=CT.query(P)
        if len(near):P=P.difference(unary_union([CAR[i] for i in near]))
        near=[j for j in ST2.query(P) if thin>1 and F[j]['fill']>=.55 and F[j]['h']>8 and F[j]['face']>.5 and F[j]['L']*(F[j]['h']-F[j]['low'])>=40 and not behind(own,F[j])]
        if near:P=P.difference(unary_union([front[j] for j in near])).buffer(-.15).buffer(.15,join_style=2)      # nothing stands between a photo wall and the street
        near=SKT.query(P) if thin>1 else []                         # the slab right behind a photo hides nothing that the photo does not
        if len(near):P=P.difference(unary_union([SK[j] for j in near])).buffer(-.3).buffer(.3,join_style=2)
        for q in getattr(P,'geoms',[P]):
            if q.geom_type!='Polygon' or q.area<5:continue
            q=Polygon(q.exterior).simplify(.25)
            if q.geom_type!='Polygon' or q.area<5 or q.buffer(-(.35 if h<4.5 else thin)).is_empty:continue
            x=np.array(q.exterior.coords)[:-1];x=x if q.exterior.is_ccw else x[::-1];out.append([round(float(h),1),*[int(y) for y in c],*(x*10).round().astype(int).ravel().tolist()])
    for i,f in enumerate(F):
        A,B,n=f['A'],f['B'],f['n']
        if f['face']>.35:front.append(Polygon([A+n*.1,B+n*.1,B+n*min(f['dist'],45),A+n*min(f['dist'],45)]))
        else:front.append(Polygon([A+n*.1,B+n*.1,B+n*1.5,A+n*1.5]))
    ST2=STRtree(front);SKT=STRtree(SK)
    for i,f in enumerate(F):                                          # side walls start exactly at the end of a front (tidy.py)
        f['side_']=[next((g for g in F if g is not f and np.allclose(g['A'],f[e],atol=.01) and abs(g['d']@f['d'])<.75 and g['face']<min(.76,f['face']) and g['d']@f['n']<-.5),None) for e in'AB']
    sd_={id(g) for f in F for g in f['side_'] if g is not None}
    for i,f in enumerate(F):
        A,B,n=f['A'],f['B'],f['n']
        if f['face']<=.35 or f['fill']<.5 or id(f) in sd_:continue
        D=DEPTH if f['h']>4 else .8                                  # low: a compound wall, not a house
        a_,b_=(g['d']/max(.4,-g['d']@n) if g is not None and g['d']@n<-.4 else -n for g in f['side_']);A,B=A+f['d']*.2,B-f['d']*.2;P=Polygon([A+a_*.35,B+b_*.35,B+b_*D,A+a_*D]).buffer(0);bk=[j for j in ST.query(P,predicate='intersects') if j!=i and F[j]['n']@n>.8 and F[j]['h']>f['h']+1 and behind(f,F[j])]
        if bk:P=P.difference(unary_union([Polygon([F[j]['A']+n*.3,F[j]['B']+n*.3,F[j]['B']-n*40,F[j]['A']-n*40]).buffer(.05) for j in bk]))      # up to the front of a tower behind it, full depth beside the tower
        hide=[j for j in ST2.query(P,predicate='intersects') if j!=i and F[j]['fill']>.5 and F[j]['low']<f['h']-2 and F[j]['h']>3 and not behind(f,F[j])]
        Q=P.difference(unary_union([front[j] for j in hide])) if hide else P;Q=Q.buffer(-1).buffer(1,join_style=2)      # never between the street and another photo wall, no slabs under 2 m
        Z=Polygon([A-n*.35,B-n*.35,B-n*.9,A-n*.9]);hide=[j for j in ST2.query(Z,predicate='intersects') if j!=i and F[j]['fill']>.5 and F[j]['h']>3 and F[j]['h']>f['h']-4]
        put(Q,f['h'],f['c'],own=f);put(Polygon([A-n*.35,B-n*.35,B-n*1.5,A-n*1.5]),f['h'],f['c'],.3,f)                       # always at least a slab right behind the photo
    # building line: distance of the photo fronts from the loop, per side and 10 m
    N=len(r);line={}
    for sd in(-1,1):
        G=[(f['s'],f['dist'],f['L']) for f in F if f['side']==sd and f['face']>.6 and f['fill']>.5 and f['h']>4]
        for a in range(0,N,10):
            q=sorted((d,l) for s_,d,l in G if abs((s_-a+N/2)%N-N/2)<22)
            if q:c=np.cumsum([l for _,l in q]);b=(a+10)%N;D=q[int(np.searchsorted(c,c[-1]*.3))][0];line[sd,a]=Polygon([r[a],r[b],r[b]+nrm[b]*sd*D,r[a]+nrm[a]*sd*D]).buffer(.5)
    LN=list(line.values());LT=STRtree(LN)
    boxes=len(out);FR=STRtree(front);n2=0
    SP=json.load(open('tools/quads.json'));X=[Point(x) for x in SP.pop('_clear')];QU=unary_union([Polygon(q['poly']) for q in SP.values()])      # put together by hand, or gone today: quads.py
    for h,co in json.load(open('cache/dropped.json')):               # footprints world.py had to clear away: what lies behind the fronts comes back
        P=Polygon(co).buffer(0)
        if any(P.contains(x) for x in X) or P.intersection(QU).area>.4*P.area:continue
        P=P.difference(QU.buffer(.3));j=FR.query(P);P=P.difference(unary_union([front[i].buffer(.3) for i in j])) if len(j) else P;j=LT.query(P);P=P.difference(unary_union([LN[i] for i in j])) if len(j) else P;P=P.buffer(-2.5).buffer(2.5)                    # strips under 5 m would stand as bare columns between the photo fronts
        if P.is_empty or P.area<20:continue
        w_=[F[i] for i in ST.query(P.buffer(3),predicate='intersects') if F[i]['face']>.35]
        k=len(out);b=max(w_,key=lambda f:f['L']*f['h']) if w_ else None;put(P,b['h'] if b else h,b['c'] if b else (0,0,0));n2+=len(out)-k
    # ends of a front no photo shows from the side: export.py hangs the front's own picture there, as deep as the house is
    OP=[(x[0],Polygon(np.reshape(x[4:],(-1,2))/10.)) for x in out];OT=STRtree([p for _,p in OP]);SD=[];ins=lambda p,h:any(OP[j][0]>=h for j in OT.query(Point(p),predicate='within'))
    for f in F:
        if f['face']<=.35 or id(f) in sd_ or f['h']<3.5:continue
        for e,g,o in(('A',f['side_'][0],-f['d']),('B',f['side_'][1],f['d'])):
            if g is not None:continue
            T_=np.arange(.75,12.1,.25);m=0
            for t in T_:
                if not ins(f[e]-o*.7-f['n']*t,f['h']-.5):break
                m=t
            if m<.75 or np.mean([ins(f[e]+o*.6-f['n']*t,f['h']-1) for t in T_[T_<=m]])>.7:continue
            SD.append([f['k'],*f['A'],*f['B'],*f[e],*o,round(float(m)+.1,2),f['h']])
    out=apart(out,[(q['h'],Polygon(q['poly'])) for q in SP.values()])
    json.dump(SD,open('cache/sides.json','w'));print('ends closed',len(SD))
    json.dump([[f['h'],*f['A'],*f['B']] for f in F if f['fill']>=.55 and f['L']*(f['h']-f['low'])>=40],open('cache/goodwalls.json','w'));json.dump(out,open('public/data/solids.json','w'),separators=(',',':'));print('fronts',len(F),'solids behind them',boxes,'footprints restored',n2,'KB',os.path.getsize('public/data/solids.json')>>10)
if __name__=='__main__':
    t=np.r_[np.full(30,20.),np.full(4,3.),np.full(30,20.)];assert len(runs(t,.3))==1 and len(runs(np.r_[np.full(30,20.),np.full(30,8.)],.3))==2
    v=np.array([[0,5,0],[9,5,0],[9,5,9],[0,5,9.]]);r_=np.stack([np.linspace(-9,18,28),0*np.arange(28)],1);S_=unary_union(skin(v,np.array([[0,1,2],[0,2,3]]),r_,cKDTree(r_),np.random.default_rng(1)));assert S_.contains(Point(4.5,3)) and not S_.contains(Point(4.5,5.5))
    a_=apart([[9,1,1,1,0,0,100,0,100,100,0,100],[20,1,1,1,50,0,150,0,150,100,50,100]],[]);assert sorted(Polygon(np.reshape(x[4:],(-1,2))).area for x in a_)==[5000,10000]
    main()
