"""The houses as an open data set, for use outside the game: open.py <new directory>
houses/*.glb (quads.json), street/<section>.glb (measured photo walls), houses.geojson, photos.csv. Only what a photo shows: no invented side walls, no guessed map houses."""
from common import *
import cv2,csv,struct,trimesh,datetime
from PIL import Image
from shapely.geometry import Polygon
OUT=os.path.abspath(sys.argv[1]);[os.makedirs(f'{OUT}/{d}',exist_ok=True) for d in('houses','street')]
ll=lambda p:[[round(float(ORIGIN[0]+x/KX),7),round(float(ORIGIN[1]+y/KY),7)] for x,y in p]
gl=lambda v:np.stack([v[:,0],v[:,2],-v[:,1]],1)                          # x east, y north, z up -> glTF: y up, -z north
def tex(f,q=85):
    im=Image.fromarray(cv2.imread(f)[...,::-1]);b=__import__('io').BytesIO();im.save(b,'JPEG',quality=q);b.seek(0);return Image.open(b)
def mat(n,**k):return trimesh.visual.material.PBRMaterial(name=n,metallicFactor=0.,roughnessFactor=.9,**k)
def quad(a,b,h,m,z=0.):
    v=np.array([[*a,z],[*b,z],[*b,h],[*a,h]]);return trimesh.Trimesh(gl(v),[[0,1,2],[0,2,3]],visual=trimesh.visual.TextureVisuals(uv=[[0,0],[1,0],[1,1],[0,1]],material=m),process=False)
def house(name,s,Q):
    P=np.array(s['poly'],float);o=np.array(Polygon(P).centroid.coords[0]);P=P-o;h=s['h'];sc=trimesh.Scene();c=np.mean([q[6] for q in Q.values()],0);gray=mat('no photo',baseColorFactor=[*c,1.])
    for i,(a,b) in enumerate(zip(P,np.roll(P,-1,0))):sc.add_geometry(quad(a,b,h,mat(f'front {i}',baseColorTexture=tex(f'public/tex/f/q_{name}_{i}.webp')) if i in Q else gray),geom_name=f'wall_{i}')
    v,f=trimesh.creation.triangulate_polygon(Polygon(P),engine='earcut');n=trimesh.Trimesh(np.c_[v,np.full(len(v),h)],f,process=False)
    if n.face_normals[0][2]<0:f=f[:,::-1]
    sc.add_geometry(trimesh.Trimesh(gl(np.c_[v,np.full(len(v),h)]),f,visual=trimesh.visual.TextureVisuals(uv=np.zeros((len(v),2)),material=gray),process=False),geom_name='roof');sc.export(f'{OUT}/houses/{name}.glb');return o
def section(k,e):
    """walls as in the game (export.py), without its e last corners: sides nobody photographed"""
    b=open(f'public/data/c/{k}.bin','rb').read();n,m,wide,*q=struct.unpack('<3I6f',b[:36]);lo,st=np.array(q[:3]),np.array(q[3:]);v=np.frombuffer(b,'<u2',n*3,36).reshape(-1,3)*st+lo;p=36+(n*3+n%2)*2;uv=np.frombuffer(b,'<u2',n*2,p).reshape(-1,2)/65535;f=np.frombuffer(b,'<u4' if wide else '<u2',m*3,p+n*4).reshape(-1,3).astype(int)
    f=f[(f<n-e).all(1)];x=v[f];f=f[np.linalg.norm(np.cross(x[:,1]-x[:,0],x[:,2]-x[:,0]),axis=1)>.02]
    if not len(f):return None
    u,f=np.unique(f,return_inverse=True);f=f.reshape(-1,3);v,uv=v[u],uv[u];t=mat('photo',baseColorTexture=tex(f'public/data/c/{k}_x.webp',82),doubleSided=True);trimesh.Trimesh(gl(v),f,visual=trimesh.visual.TextureVisuals(uv=uv,material=t),process=False).export(f'{OUT}/street/{k}.glb');return v
def used():
    """photo id -> where it was used"""
    U={};S=json.load(open('tools/quads.json'));z=np.load('cache/sfm.npz')['id'];C=json.load(open('cache/plan.json'))['chunks'];D={}
    for n,s in S.items():
        if n!='_clear':[U.setdefault(str(p[0]),set()).add('houses/'+n) for f in s['fronts'] for p in f[2]]
    for k,c in enumerate(C):
        if not c or not os.path.exists(f'{OUT}/street/{k}.glb'):continue
        if 'dash' in c:
            w=D.setdefault(c['dash'],np.load(f"cache/dash/{c['dash']}/world.npz"));ids=w['id'][w['use'][w['k']==k].any(0)]
        else:ids=z[c['cams']]
        [U.setdefault(str(i),set()).add(f'street/{k}') for i in ids]
    return U
if __name__=='__main__':
    S=json.load(open('tools/quads.json'));S.pop('_clear');A={}
    for q in json.load(open('public/data/quads.json')):n,c=q[0][2:].rsplit('_',1);A.setdefault(n,{})[int(c)]=q
    F=[]
    for n,s in S.items():
        if n not in A:continue
        o=house(n,s,A[n]);F.append(dict(type='Feature',geometry=dict(type='Polygon',coordinates=[ll(s['poly']+s['poly'][:1])]),properties=dict(id=n,model=f'houses/{n}.glb',origin=ll([o])[0],height_m=s['h'],height='estimated from photos',walls_with_photo=sorted(A[n]),photos=sorted({str(p[0]) for f in s['fronts'] for p in f[2]}))))
    C=json.load(open('public/data/chunks.json'));V={k:section(k,c.get('e',0)) for k,c in C.items() if os.path.exists(f'public/data/c/{k}_x.webp')}
    for k,v in V.items():
        if v is not None:a,b=v[:,:2].min(0),v[:,:2].max(0);F.append(dict(type='Feature',geometry=dict(type='Polygon',coordinates=[ll([a,[b[0],a[1]],b,[a[0],b[1]],a])]),properties=dict(id=f'street-{k}',model=f'street/{k}.glb',origin=list(ORIGIN),height='measured',note='box around all fronts of a 48 m stretch of street')))
    for a in F:a['properties']={k:v for k,v in a['properties'].items()}
    json.dump(dict(type='FeatureCollection',features=F),open(f'{OUT}/houses.geojson','w'),ensure_ascii=False,indent=1)
    U=used();ids=sorted(U);M={};[M.update(r) for r in pmap(lambda i:graph('',ids=','.join(ids[i:i+50]),fields='creator,captured_at'),range(0,len(ids),50),6)]
    with open(f'{OUT}/photos.csv','w',newline='') as f:
        w=csv.writer(f);w.writerow(['photo','author','date','used_in'])
        for i in ids:m=M.get(i,{});w.writerow([f'https://www.mapillary.com/app/?pKey={i}',(m.get('creator') or {}).get('username','unknown'),str(datetime.datetime.fromtimestamp(m['captured_at']/1000).date()) if m.get('captured_at') else '',' '.join(sorted(U[i]))])
    g=[os.path.join(d,x) for d in('houses','street') for x in os.listdir(f'{OUT}/{d}')];t=trimesh.load(f'{OUT}/{g[0]}');assert t.extents[1]>3                  # y is up
    print('houses',len(A),'street sections',sum(v is not None for v in V.values()),'photos',len(ids),'without author',sum(not M.get(i,{}).get('creator') for i in ids),'MB',sum(os.path.getsize(f'{OUT}/{x}') for x in g)>>20)
