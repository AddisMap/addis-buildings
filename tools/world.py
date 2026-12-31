"""OSM/Overture/DEM -> public/data/world.json, buildings.json. Coordinates: local metres, x east, y north."""
from common import *
from plan import frame,CH
from PIL import Image
from scipy.ndimage import gaussian_filter,map_coordinates
from scipy.spatial import cKDTree
from shapely.geometry import Polygon,LineString,Point
from shapely.strtree import STRtree
import heapq
X0,Y0=xy(BBOX[0],BBOX[1]);X1,Y1=xy(BBOX[2],BBOX[3])
r,tan=frame();RT=cKDTree(r);nrm=np.stack([tan[:,1],-tan[:,0]],1)
# --- terrain
def dem(z):
    import glob;T={tuple(map(int,os.path.basename(f)[:-4].split('_')[1:])):f for f in glob.glob(f'cache/dem/{z}_*.png')}
    xs=sorted({k[0]for k in T});ys=sorted({k[1]for k in T});H=np.zeros((256*len(ys),256*len(xs)))
    for (x,y),f in T.items():
        a=np.asarray(Image.open(f).convert('RGB')).astype(float);H[(y-ys[0])*256:(y-ys[0]+1)*256,(x-xs[0])*256:(x-xs[0]+1)*256]=a[...,0]*256+a[...,1]+a[...,2]/256-32768
    def f(x,y,s):
        lo,la=np.asarray(x)/KX+ORIGIN[0],np.asarray(y)/KY+ORIGIN[1];u=((lo+180)/360*2**z-xs[0])*256-.5;v=((1-np.arcsinh(np.tan(np.radians(la)))/np.pi)/2*2**z-ys[0])*256-.5
        return map_coordinates(s,[v,u],order=1,mode='nearest')
    return H,f
H,f=dem(13);Hs=gaussian_filter(H,4.5);st=25;gx=np.arange(X0-900,X1+900,st);gy=np.arange(Y0-900,Y1+900,st);GX,GY=np.meshgrid(gx,gy);T=f(GX,GY,Hs);base=float(f([0],[0],Hs)[0]);T-=base
H2,f2=dem(10);far=[]
A=np.linspace(0,2*np.pi,181);R=np.array([1500,2600,4000,6000,8500,11500,15000,19000,24000,30000,36000]);FX,FY=R[:,None]*np.cos(A),R[:,None]*np.sin(A);F=f2(FX,FY,gaussian_filter(H2,1.2))-base
print('terrain',T.min().round(),T.max().round(),'far max',F.max().round())
# --- roads
d,N=load_osm();W={'trunk':11,'primary':10.5,'secondary':9,'tertiary':8,'trunk_link':6.5,'primary_link':6.5,'secondary_link':6,'residential':6,'unclassified':6,'service':4,'pedestrian':4}
ways=[e for e in d if e['type']=='way' and e.get('tags',{}).get('highway') in W and 'tunnel' not in e['tags']]
adj={}
for e in ways:
    for a,b in zip(e['nodes'],e['nodes'][1:]):
        L=float(np.linalg.norm(N[a]-N[b]));adj.setdefault(a,[]).append((b,L));adj.setdefault(b,[]).append((a,L))
LIFT,RAMP=5.6,95;D={};q=[];LS={e['id']:LineString([N[k]for k in e['nodes']]) for e in ways};WT=STRtree([LS[e['id']] for e in ways]);under={}
def crossings(e):                                                   # ways that pass over/under e without sharing a node
    for i in WT.query(LS[e['id']],predicate='intersects'):
        o=ways[i]
        if o is not e and not set(o['nodes'])&set(e['nodes']):yield o,LS[e['id']].intersection(LS[o['id']])
for e in ways:
    t=e['tags']
    if t.get('bridge','no')=='no':continue
    X=list(crossings(e))
    if t.get('junction')=='roundabout':                              # street-level roundabout on a bridge: the through road runs in an underpass
        for o,p in X:
            if 'bridge' not in o['tags'] and o['tags']['highway'] in('trunk','primary','secondary'):under.setdefault(o['id'],[]).append(LS[o['id']].project(p.centroid))
    elif t['highway'] in('trunk','primary','secondary') and LS[e['id']].length>14 and any(o['tags']['highway']!='service' for o,_ in X):   # a flyover crosses a road; a stream bridge stays level
        for k in e['nodes']:D[k]=0.;q.append((0.,k))
print('underpasses',len(under),'flyover nodes',len(q))
# where a slip road the loop drives on joins the flyover, both are back on the ground: the deck comes down before that point
_l={k for e in ways if e['tags']['highway'].endswith('_link') and e['tags'].get('bridge','no')=='no' for k in(e['nodes'][0],e['nodes'][-1])};_b={k for e in ways if LS[e['id']] and D.keys()&set(e['nodes']) or e['tags']['highway'] in('trunk','primary') for k in e['nodes'] if not e['tags']['highway'].endswith('_link')}
_near=cKDTree(r);GR={k for k in _l&_b if _near.query(N[k])[0]<30};heapq.heapify(q)
while q:
    c,u=heapq.heappop(q)
    if c>D[u]:continue
    for v,l in adj[u]:
        if v not in GR and c+l<min(D.get(v,1e9),RAMP):D[v]=c+l;heapq.heappush(q,(c+l,v))
E={k:0. for k in GR};q=[(0.,k) for k in GR]
while q:
    c,u=heapq.heappop(q)
    if c>E[u]:continue
    for v,l in adj[u]:
        if c+l<min(E.get(v,1e9),RAMP+75):E[v]=c+l;heapq.heappush(q,(c+l,v))
def lift(k):
    x=min(1,D.get(k,RAMP)/RAMP);y=min(1,max(0,E.get(k,1e9)-75)/RAMP);return min(LIFT*(1-x*x*(3-2*x)),LIFT*y*y*(3-2*y))
roads=[];box=Polygon([(X0-300,Y0-300),(X1+300,Y0-300),(X1+300,Y1+300),(X0-300,Y1+300)])
for e in ways:
    t=e['tags'];p=np.array([N[k]for k in e['nodes']]);l=np.array([lift(k)for k in e['nodes']])
    if not box.contains(Point(p[len(p)//2])):continue
    s=np.r_[0,np.cumsum(np.hypot(*np.diff(p,axis=0).T))]
    if s[-1]<1:continue
    g=np.unique(np.r_[s,np.arange(0,s[-1],8)]);P=np.stack([np.interp(g,s,p[:,0]),np.interp(g,s,p[:,1])],1);Lq=np.interp(g,s,l)
    if e['id'] in under:
        c=under[e['id']];x=np.clip((np.maximum(np.maximum(min(c)-g,g-max(c)),0)-9)/80,0,1);Lq=-5.3*(1-x*x*(3-2*x))
    one=t.get('oneway')=='yes' or t.get('junction')=='roundabout';w=W[t['highway']]
    if t.get('lanes','').isdigit():w=max(w if t['highway'] not in('residential','service') else 5,int(t['lanes'])*3.3)
    elif not one and t['highway'] in('primary','secondary','trunk'):w+=3
    if e['id'] in under:w=(int(t['lanes']) if t.get('lanes','').isdigit() else 2)*3.3
    roads.append(dict(c=t['highway'],w=round(w,1),o=int(one),n=t.get('name:en') or t.get('name') or '',p=P.round(2).ravel().tolist(),l=Lq.round(2).tolist() if abs(Lq).max()>.05 else 0))
RL=[LineString(np.reshape(x['p'],(-1,2))) for x in roads];RS=STRtree([l.buffer(x['w']/2) for l,x in zip(RL,roads)])
# route lift: follow lifted roads the loop drives on
rl=np.zeros(len(r))
for i,(p,t) in enumerate(zip(r,tan)):
    best=(4.,0)
    for x,l in zip(roads,RL):
        if not x['l'] or min(x['l'])<0:continue
        dd=l.distance(Point(p))
        if dd<best[0]:
            a=l.project(Point(p));q0=np.reshape(x['p'],(-1,2));s=np.r_[0,np.cumsum(np.hypot(*np.diff(q0,axis=0).T))];u=l.interpolate(min(a+2,l.length));v=l.interpolate(max(a-2,0));w=np.array([u.x-v.x,u.y-v.y])
            if abs(w@t)>.8*np.linalg.norm(w):best=(dd,float(np.interp(a,s,x['l'])))
    rl[i]=best[1]
from scipy.ndimage import gaussian_filter1d;rl=gaussian_filter1d(rl,4,mode='wrap')
# --- buildings
B=[(np.array(g['coordinates'][0] if g['type']=='Polygon' else g['coordinates'][0][0]),h,fl,src) for g,h,fl,src in json.load(open('cache/overture.json'))]
# named OSM buildings missing from Overture
import re
OT=STRtree([Polygon(np.stack(xy(c[:,0],c[:,1]),1)).buffer(0) for c,*_ in B]);LL={e['id']:(e['lon'],e['lat']) for e in d if e['type']=='node'};named=set()
for e in d:
    t=e.get('tags',{})
    if e['type']!='way' or 'building' not in t or not any(k.startswith('name') for k in t) or len(e['nodes'])<4 or t.get('level','0').startswith('-'):continue
    c=np.array([LL[k] for k in e['nodes']]);P=Polygon(np.stack(xy(c[:,0],c[:,1]),1)).buffer(0);hit=[i for i in OT.query(P) if OT.geometries[i].intersection(P).area>.25*min(P.area,OT.geometries[i].area)]
    lv=re.match(r'\d+',t.get('building:levels',''))
    if not hit:named.add(len(B));B.append((c,None,int(lv[0]) if lv else (3 if P.area>3000 else None),'osm'))
    else:named.update(hit)
print('added named OSM buildings',sum(x[3]=='osm' for x in B))
plan=json.load(open('cache/plan.json'));Z=np.load('cache/sfm.npz');pts=[]
for c,a in plan['align'].items():
    m=Z['pc']==int(c);co,si=math.cos(a['th']),math.sin(a['th']);p=Z['pts'][m][::4].astype(float);C=Z['C'][Z['cc']==int(c)];_,i=cKDTree(C[:,:2]).query(p[:,:2]);h=p[:,2]-C[i,2]+2;q=(p[:,:2]-a['o'])@np.array([[co,si],[-si,co]])+a['o']+np.array(a['sh']);k=(h>2.5)&(h<110);pts.append(np.c_[q[k],h[k]])
pts=np.concatenate(pts);PT=cKDTree(pts[:,:2])
wall={}                                             # reconstructed corridor half-widths per route metre
for k,c in enumerate(plan['chunks']):
    if not c:continue
    lo,hi=-22.,14.
    try:
        m=np.load(f'cache/chunk/{k}/mesh.npz')['v'];_,i=RT.query(m[:,:2]);t=((m[:,:2]-r[i])*nrm[i]).sum(1);b=(m[:,2]>1)&(m[:,2]<9)
        if (b&(t>5)).sum()>50:hi=float(np.clip(np.percentile(t[b&(t>5)],60),12,40))
        if (b&(t<-12)).sum()>50:lo=float(np.clip(np.percentile(t[b&(t<-12)],40),-55,-20))
    except FileNotFoundError:pass
    for s in range(c['a'],min(c['a']+CH,len(r))):wall[s]=(lo-5,hi+5)
rng=np.random.default_rng(7);out=[];nd=nh=ng=0;DR=[]
GO=[Polygon(c) for _,c in (json.load(open('cache/gone.json')) if os.path.exists('cache/gone.json') else [])];GT=STRtree(GO)      # gaps.py: the photos show no house there
gone=lambda P:any(P.area<2.5*GO[i].area and P.intersection(GO[i]).area>.8*GO[i].area for i in GT.query(P))
for bi,(co,h,fl,src) in enumerate(B):
    p=np.stack(xy(co[:,0],co[:,1]),1)[:-1];P=Polygon(p)
    if not P.is_valid or P.area<12:continue
    P=P.simplify(.4);p=np.array(P.exterior.coords)[:-1]
    if len(p)<3:continue
    dd,i=RT.query(p);tt=((p-r[i])*nrm[i]).sum(1);
    if any((s in wall and wall[s][0]<t<wall[s][1]) or abs(t)<7 for s,t in zip(i,tt) if abs(t)<62) :
        nd+=1
        if gone(P):ng+=1;continue
        DR.append([float(h or (fl*3.3+1 if fl else 3.3*(4 if P.area>260 else 2)+1)),p.tolist()]);continue
    j=RS.query(P);inter=[RS.geometries[k].intersection(P).area for k in j if roads[k]['c']!='service']
    if sum(inter)>(.5 if bi in named and P.area>1500 else .12)*P.area:nd+=1;continue
    if inter:                                        # keep carriageways free
        Q=P
        for k in j:
            if roads[k]['c']!='service':Q=Q.difference(RL[k].buffer(roads[k]['w']/2+.7))
        if Q.is_empty:nd+=1;continue
        if Q.geom_type!='Polygon':Q=max((g for g in Q.geoms if g.geom_type=='Polygon'),key=lambda g:g.area)
        P=Polygon(Q.exterior).simplify(.4)
        if P.geom_type!='Polygon' or P.area<12:nd+=1;continue
        p=np.array(P.exterior.coords)[:-1]
    if not Polygon(p).exterior.is_ccw:p=p[::-1]
    c=P.centroid;near=PT.query_ball_point([c.x,c.y],min(18,math.sqrt(P.area)/2+3));A_=P.area
    main=min([RL[k].distance(P) for k in STRtree(RL).query(P.buffer(45))]+[99]) if 0 else 99
    if h:hh=h
    elif fl:hh=fl*3.3+1
    elif len(near)>=25:hh=float(np.clip(np.percentile(pts[near,2],93),3,75));nh+=1
    else:
        x=rng.random();rd=float(dd.min());big=A_>260
        if rd<90 and big:hh=3.3*rng.integers(4,13)+1
        elif big:hh=3.3*(rng.integers(3,8) if x<.55 else rng.integers(1,4))+1
        elif A_>110:hh=3.3*(rng.integers(2,5) if x<.4 else 1)+.8
        else:hh=2.8+x*.8
    if gone(Polygon(p)):ng+=1;continue
    out.append([round(hh,1),*(p*10).round().astype(int).ravel().tolist()])
print('buildings',len(out),'dropped',nd,'no longer there',ng,'SfM heights',nh,'roads',len(roads))
trees=json.load(open('cache/things.json')) if os.path.exists('cache/things.json') else dict(trees=[],lamps=[])
for e in d:
    if e['type']=='node' and e.get('tags',{}).get('natural')=='tree':trees['trees'].append([*N[e['id']].round(1).tolist(),7,0])
green=[]
for e in d:
    t=e.get('tags',{})
    if e['type']=='way' and (t.get('leisure') in('park','garden','pitch') or t.get('landuse') in('grass','forest','cemetery','recreation_ground') or t.get('natural') in('wood','scrub','grassland')):
        p=np.array([N[k]for k in e['nodes']])
        if len(p)>3:green.append(p.round(1).ravel().tolist())
json.dump(dict(bbox=[float(X0),float(Y0),float(X1),float(Y1)],dem=dict(x0=float(gx[0]),y0=float(gy[0]),st=st,nx=len(gx),ny=len(gy),h=T.round(2).ravel().tolist()),far=dict(r=R.tolist(),n=len(A),h=F.round().ravel().tolist()),roads=roads,route=r.round(2).ravel().tolist(),lift=rl.round(2).tolist(),green=green,trees=trees['trees'],lamps=trees['lamps'],ch=CH,chunks=[k for k,c in enumerate(plan['chunks']) if c]),open('public/data/world.json','w'),separators=(',',':'),ensure_ascii=False)
json.dump(DR,open('cache/dropped.json','w'))                      # for solids.py
json.dump(out,open('public/data/buildings.json','w'),separators=(',',':'))
for f_ in('world','buildings'):print(f_,os.path.getsize(f'public/data/{f_}.json')//1024,'KB')
print('route lift max',rl.max(),'at',int(rl.argmax()))
