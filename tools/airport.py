"""Bole airport: cache/airport.json (Overpass, aeroway=* around the field) -> public/data/airport.json; extends the terrain in world.json over it. Run after world.py."""
from common import *
import glob,heapq,shapely
from PIL import Image
from scipy.ndimage import gaussian_filter,map_coordinates
from shapely.geometry import Polygon,LineString,Point,box
from shapely.ops import unary_union,polygonize
d=json.load(open('cache/airport.json'))['elements'];N={e['id']:tuple(float(v) for v in xy(e['lon'],e['lat'])) for e in d if e['type']=='node'};W={e['id']:e for e in d if e['type']=='way'}
pts=lambda e:[N[k] for k in e['nodes']];of=lambda *k:[e for e in W.values() if e.get('tags',{}).get('aeroway') in k];r1=lambda p:[round(float(v),1) for q in p for v in q]
# --- terrain: same grid, smoothing and zero as world.py, more columns east and rows south
w=json.load(open('public/data/world.json'));D=w['dem'];X1,Y0,st=4250,-2925,D['st']
T={tuple(map(int,os.path.basename(f)[:-4].split('_')[1:])):f for f in glob.glob('cache/dem/13_*.png')};xs=sorted({k[0]for k in T});ys=sorted({k[1]for k in T});H=np.zeros((256*len(ys),256*len(xs)))
for (x,y),f in T.items():a=np.asarray(Image.open(f).convert('RGB')).astype(float);H[(y-ys[0])*256:(y-ys[0]+1)*256,(x-xs[0])*256:(x-xs[0]+1)*256]=a[...,0]*256+a[...,1]+a[...,2]/256-32768
H=gaussian_filter(H,4.5)
def hgt(x,y):
    lo,la=np.asarray(x)/KX+ORIGIN[0],np.asarray(y)/KY+ORIGIN[1];return map_coordinates(H,[((1-np.arcsinh(np.tan(np.radians(la)))/np.pi)/2*2**13-ys[0])*256-.5,((lo+180)/360*2**13-xs[0])*256-.5],order=1,mode='nearest')
if D['nx']>218:print('terrain already extended: run world.py first');raise SystemExit(1)
base=float(hgt([0],[0])[0]);old=np.reshape(D['h'],(D['ny'],D['nx']));south=max(0,int(np.ceil((D['y0']-Y0)/st)));nx=max(D['nx'],int((X1-D['x0'])/st)+1);y0=D['y0']-south*st;ny=D['ny']+south
GX,GY=np.meshgrid(D['x0']+st*np.arange(nx),y0+st*np.arange(ny));G=hgt(GX,GY)-base;err=np.abs(G[south:,:D['nx']]-old).max();assert err<.02,err;G[south:,:D['nx']]=old
print('terrain',nx,ny,'agrees with the old one to',round(float(err),3),'m')
# the field is levelled: long smooth slopes under the paving, back to the natural ground 220 m away and near the circuit
pave=unary_union([Polygon(pts(e)).buffer(0) for e in of('apron','hangar','terminal')]+[LineString(pts(e)).buffer(25) for e in of('runway','taxiway','stopway')]);shapely.prepare(pave);C=shapely.points(GX,GY);near=shapely.distance(C,pave);R=LineString(np.reshape(w['route'],(-1,2)));shapely.prepare(R);k=np.clip(1-near/220,0,1)*np.clip((shapely.distance(C,R)-120)/150,0,1);k=k*k*(3-2*k);G=(G+(gaussian_filter(G,13,mode='nearest')-G)*k)
D.update(nx=nx,ny=ny,y0=y0,h=G.round(2).ravel().tolist());print('levelled by at most',round(float(np.abs((G[south:,:D['nx']][:old.shape[0],:old.shape[1]]-old)).max()),1),'m')
hz=lambda x,y:map_coordinates(G,[(np.asarray(y)-y0)/st,(np.asarray(x)-D['x0'])/st],order=3)
# --- paving
def tri(P,s):                                                    # polygon -> triangles no larger than a grid cell, so that they follow the terrain
    V={};I=[];a=P.bounds
    for i in range(int(a[0]//s),int(a[2]//s)+1):
        for j in range(int(a[1]//s),int(a[3]//s)+1):
            c=P.intersection(box(i*s,j*s,i*s+s,j*s+s))
            if c.area<.05:continue
            for g in getattr(c,'geoms',[c]):
                if g.geom_type!='Polygon' or g.area<.02:continue
                for t in shapely.constrained_delaunay_triangles(g).geoms:
                    q=list(shapely.geometry.polygon.orient(t).exterior.coords)[:3];I+=[V.setdefault((round(x,2),round(y,2)),len(V)) for x,y in q]
    return list(V),I
flat=lambda V:[round(v,2) for q in V for v in q]
RW=[]
for ref in('07L/25R','07R/25L'):
    P=np.array([q for e in of('runway') if e['tags'].get('ref')==ref for q in pts(e)]);P=P[P[:,0].argsort()];a,b=P[0],P[-1];u=(b-a)/np.linalg.norm(b-a);print(ref,'length',round(float(np.linalg.norm(b-a))),'off straight',round(float(np.abs((P-a)@[-u[1],u[0]]).max()),1),'m');RW.append(dict(n=ref.split('/'),p=r1([a,b]),w=45))
stop=unary_union([LineString(pts(e)).buffer(22.5,cap_style='flat') for e in of('stopway')]);rwy=unary_union([LineString(np.reshape(r['p'],(2,2))).buffer(30,cap_style='flat') for r in RW])
def smooth(p,n=2):                                               # corner cutting: OSM has few points in the curves
    p=[tuple(q) for q in p]
    for _ in range(n):p=[p[0]]+[tuple(np.add(np.multiply(a,1-t),np.multiply(b,t))) for a,b in zip(p,p[1:]) for t in(.25,.75)]+[p[-1]]
    return p
taxi=[LineString(smooth(pts(e))) for e in of('taxiway')];apron=unary_union([Polygon(pts(e)).buffer(0) for e in of('apron')]);asph=unary_union([t.buffer(15,cap_style='round') for t in taxi]+[rwy,stop]).buffer(6).buffer(-6)
# --- buildings
rel=[e for e in d if e['type']=='relation'][0];rg=lambda role:[Polygon(pts(W[m['ref']])).buffer(0) for m in rel['members'] if m['role']==role]
term=[('main',rg('outer')[0].difference(unary_union(rg('inner'))))]+[(k,Polygon(pts(W[i])).buffer(0)) for k,i in(('t1',27509240),('dom',890759505))];term[2]=('dom',term[2][1].difference(term[1][1].buffer(.5)));term[1]=('t1',term[1][1].difference(term[0][1].buffer(.5)))
hang=[('hangar',Polygon(pts(e)).buffer(0)) for e in of('hangar')];halls=[];allb=unary_union([p for _,p in term+hang])
for k,P in term+hang:
    P=max(getattr(P,'geoms',[P]),key=lambda g:g.area).simplify(.4);h=k=='hangar'
    if h:
        c=np.array(P.minimum_rotated_rectangle.exterior.coords)[:4];e=[c[1]-c[0],c[2]-c[1]];e=min(e,key=np.linalg.norm);L=np.linalg.norm(e);v=np.array([-e[1],e[0]])/L;o=min((q@(e/L) for q in c));z=lambda x,y:12+8*math.sin(math.pi*min(1,max(0,(np.array([x,y])@(e/L)-o)/L)))
        R=P.buffer(.6,join_style='mitre')
    else:R=P.buffer(5);z=lambda x,y,B=R.boundary,t=(14 if k=='main' else 10):t+6*(1-math.exp(-B.distance(Point(x,y))/16))
    sg=None
    if not h:                                                     # name goes on the longest wall that faces the city (north); on the main terminal the entrance hall, not the pier
        c=list(shapely.geometry.polygon.orient(P).exterior.simplify(2).coords);a,b=max(((a,b) for a,b in zip(c,c[1:]) if -(b[0]-a[0])>.75*math.dist(a,b) and (k!='main' or a[0]<1760)),key=lambda t:math.dist(*t));sg=[round(v,2) for v in(*a,*b)]
    V,I=tri(R,8);halls.append(dict(k=k,sign=sg,roof=[round(float(q),2) for x,y in V for q in(x,y,z(x,y))],i=I,walls=[r1([(x,y,z(x,y)) for x,y in r.segmentize(12).coords]) for r in(P.exterior,*P.interiors)]))
B=json.load(open('public/data/buildings.json'));skip=[q for q,b in enumerate(B) if -500<b[1]/10<3500 and b[2]/10<-1000 and (lambda p:p.intersection(allb).area>.1*p.area)(Polygon(np.reshape(b[1:],(-1,2))/10).buffer(0))]
# --- a plane lands on 25L, taxis round and takes off from 25R: shortest way over runway and taxiway nodes without sharp turns
adj={}
for e in of('runway','taxiway'):
    c=6 if e['tags']['aeroway']=='runway' else 1
    for a,b in zip(e['nodes'],e['nodes'][1:]):
        L=math.dist(N[a],N[b])
        if L>0:adj.setdefault(a,[]).append((b,L*c));adj.setdefault(b,[]).append((a,L*c))
rn=lambda ref:sorted({k for e in of('runway') if e['tags'].get('ref')==ref for k in e['nodes']},key=lambda k:N[k][0]);R2,R1=rn('07R/25L'),rn('07L/25R');ON=set(R1);wd=np.subtract(N[R1[0]],N[R1[-1]]);wd/=np.linalg.norm(wd);td=np.array(N[R2[-1]]);u=np.array(N[R2[0]])-td;u/=np.linalg.norm(u);best=None;hp=[];n=0
i0=[i for i,k in enumerate(R2) if (np.array(N[k])-td)@u>1700][-1];hp=[(0,n,R2[i0+1],R2[i0],None)];done={}
while hp:
    c,_,a,b,prev=heapq.heappop(hp)
    if (a,b) in done:continue
    done[a,b]=prev
    if b in ON and N[b][0]>3300 and np.subtract(N[b],N[a])@wd>.8*math.dist(N[a],N[b]):best=(a,b);break       # lined up, facing west
    for q,l in adj[b]:
        v1,v2=np.subtract(N[b],N[a]),np.subtract(N[q],N[b])
        if v1@v2<-.2*np.linalg.norm(v1)*np.linalg.norm(v2):continue
        n+=1;heapq.heappush(hp,(c+l,n,b,q,(a,b)))
way=[]
while best:way.append(N[best[1]]);best=done[best]
way=smooth(way[::-1]);print('taxi way',len(way),'nodes',round(LineString(way).length),'m')
# --- stands: the nose points away from the taxiway; size by the room there is
TX=unary_union(taxi);S=[]
for e in of('parking_position'):
    p=pts(e);p=p if TX.distance(Point(p[0]))<=TX.distance(Point(p[-1])) else p[::-1];L=LineString(p);q=L.interpolate(L.length-min(25,L.length*.6));S.append((p[-1],math.atan2(p[-1][1]-q.y,p[-1][0]-q.x)))
SPAN=dict(b787=60,b737=37,dash8=29);LEN=dict(b787=68,b737=39.5,dash8=33);route=LineString(way);place=[];foot=[];rng=np.random.default_rng(3);solid=allb.buffer(3)
def shape(p,h,k):                                                 # nose, fuselage and wing box
    c,s=math.cos(h),math.sin(h);f=lambda a,l:(p[0]+4*c-a*c+l*s,p[1]+4*s-a*s-l*c);L_,b=LEN[k],SPAN[k]/2;return unary_union([Polygon([f(0,3),f(0,-3),f(L_,-3),f(L_,3)]),Polygon([f(L_*.3,3),f(L_*.3,-3),f(L_*.62,-b),f(L_*.7,-b),f(L_*.7,b),f(L_*.62,b)])])
S=sorted(S,key=lambda s:min(math.dist(s[0],o[0]) for o in S if o is not s),reverse=True)
for p,h in S:
    room=min([math.dist(p,o[0]) for o in S if o[0]!=p]);ks=[k for k in SPAN if SPAN[k]<room+4]
    if rng.random()<.22 or len(place)>=54:continue
    for k in ks:
        f=shape(p,h,k)
        if f.intersects(solid) or f.distance(route)<20.5 or any(f.distance(g)<1.5 for g in foot):continue
        foot.append(f);place.append([k,round(p[0],1),round(p[1],1),round(h,4)]);break
od,oN=load_osm();park=unary_union([Polygon([oN[k] for k in e['nodes']]).buffer(0) for e in od if e['type']=='way' and e.get('tags',{}).get('amenity')=='parking' and len(e['nodes'])>3 and oN[e['nodes'][0]][1]<-1000 and 850<oN[e['nodes'][0]][0]<2400]);print('car parks m2',round(park.area))
clean=lambda P:unary_union([g for g in getattr(P,'geoms',[P]) if g.area>1])
conc=clean(apron.difference(allb));asph=clean(asph.union(park).difference(conc).difference(allb));ca,cb=tri(conc,25),tri(asph,25)
out=dict(rw=RW,conc=[flat(ca[0]),ca[1]],asph=[flat(cb[0]),cb[1]],lines=[r1(t.segmentize(12).coords) for t in taxi]+[r1(LineString(pts(e)).segmentize(12).coords) for e in of('parking_position')],bridges=[r1(pts(e)) for e in of('jet_bridge')],halls=halls,planes=place,way=r1(way),skip=skip)
json.dump(out,open('public/data/airport.json','w'),separators=(',',':'));json.dump(w,open('public/data/world.json','w'),separators=(',',':'),ensure_ascii=False)
import collections
print('planes',collections.Counter(p[0] for p in place),'skip',skip,'tris',len(ca[1])//3,len(cb[1])//3,[len(h['i'])//3 for h in halls],'KB',os.path.getsize('public/data/airport.json')>>10,'world',os.path.getsize('public/data/world.json')>>10)
for r in RW:
    a,b=np.reshape(r['p'],(2,2));t=np.linspace(0,1,75)[:,None];q=a+(b-a)*t;z=hz(q[:,0],q[:,1]);n_=np.array([-(b-a)[1],(b-a)[0]])/np.linalg.norm(b-a)*22;c=hz(*(q+n_).T)-hz(*(q-n_).T);print(r['n'],'height',z.min().round(1),z.max().round(1),'steepest %',round(float(np.abs(np.diff(z)).max()/50*100),2),'cross %',round(float(np.abs(c).max()/44*100),2))
if '--plot' in sys.argv:
    from PIL import ImageDraw
    k=.5;im=Image.new('RGB',(int(4700*k),int(2000*k)),'#4a5a3a');g=ImageDraw.Draw(im);X=lambda p:((p[0]+450)*k,(-900-p[1])*k)
    for M,c in((ca,'#aaa'),(cb,'#555')):
        for i in range(0,len(M[1]),3):g.polygon([X(M[0][j]) for j in M[1][i:i+3]],fill=c)
    for l in out['lines']:g.line([X(l[i:i+2]) for i in range(0,len(l),2)],fill='#fc0')
    for q,b in enumerate(B):
        if q not in skip:g.polygon([X((b[i]/10,b[i+1]/10)) for i in range(1,len(b),2)],fill='#864')
    for _,P in term+hang:g.polygon([X(p) for p in P.exterior.coords],fill='#48c')
    for f in foot:g.polygon([X(p) for p in f.exterior.coords] ,fill='#fff')
    for b in out['bridges']:g.line([X(b[:2]),X(b[-2:])],fill='#f0f',width=3)
    g.line([X(p) for p in way],fill='#f00',width=2);im.save('cache/airport.png')
