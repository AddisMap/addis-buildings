"""Download raw inputs (OSM, Mapillary metadata, elevation) into cache/."""
import json,sys,urllib.request,urllib.parse,os,time,math
from concurrent.futures import ThreadPoolExecutor
STAGE=sys.argv[1] if len(sys.argv)>1 else 'all' # osm|img|dem|all
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)),'..'))
S,W,N,E=8.980,38.756,9.014,38.803
def get(url,data=None,hdr={},tries=5):
    for i in range(tries):
        try: return urllib.request.urlopen(urllib.request.Request(url,data,{'User-Agent':'Claude',**hdr}),timeout=120).read()
        except Exception as e:
            err=e; time.sleep(2*(i+1))
    raise err
if STAGE in('all','osm') and not os.path.exists('cache/osm.json'):
    q=f'[out:json][timeout:110][bbox:{S},{W},{N},{E}];(way[building];relation[building];way[highway];way[landuse];way[leisure];way[natural];way[waterway];way[aeroway];way[railway];way[barrier];way[amenity];node[natural=tree];node[amenity];node[shop];node[highway];node[tourism];);out body;>;out skel qt;'
    b=get('https://ethiopia.overpass.openplaceguide.org/api/interpreter',urllib.parse.urlencode({'data':q}).encode()); json.loads(b)
    open('cache/osm.json','wb').write(b)
tok=open('.mapillary').read().strip()
F='id,computed_geometry,computed_altitude,computed_rotation,computed_compass_angle,camera_type,camera_parameters,captured_at,width,height,sequence,sfm_cluster,quality_score,thumb_2048_url'
def cell(b,d=0):
    u='https://graph.mapillary.com/images?'+urllib.parse.urlencode({'bbox':','.join(f'{x:.6f}' for x in b),'limit':2000,'fields':F})
    try: r=json.loads(get(u,hdr={'Authorization':'OAuth '+tok},tries=3))['data']
    except Exception as e:
        if d>3: print('fail',b,e); return []
        r=None
    if r is not None and len(r)<2000: return r
    w,s,e,n=b;mx,my=(w+e)/2,(s+n)/2
    return sum((cell(c,d+1) for c in ((w,s,mx,my),(mx,s,e,my),(w,my,mx,n),(mx,my,e,n))),[])
if STAGE in('all','img') and not os.path.exists('cache/images.json'):
    k=.0035;cs=[(W+i*k,S+j*k,min(E,W+i*k+k),min(N,S+j*k+k)) for i in range(math.ceil((E-W)/k)) for j in range(math.ceil((N-S)/k))]
    with ThreadPoolExecutor(8) as p: im={x['id']:x for r in p.map(cell,cs) for x in r}
    json.dump(list(im.values()),open('cache/images.json','w'))
# elevation: terrarium tiles z12 (wide for mountains)
os.makedirs('cache/dem',exist_ok=True)
def tile(la,lo,z): return (lo+180)/360*2**z,(1-math.asinh(math.tan(math.radians(la)))/math.pi)/2*2**z
jobs=[]
if STAGE in('all','dem'):
    for z,pad in ((13,.03),(10,.35)):
        x0,y0=map(int,tile(N+pad,W-pad,z));x1,y1=map(int,tile(S-pad,E+pad,z))
        jobs+=[(z,x,y) for x in range(x0,x1+1) for y in range(y0,y1+1)]
def dl(j):
    f='cache/dem/%d_%d_%d.png'%j
    if not os.path.exists(f):
        b=get('https://s3.amazonaws.com/elevation-tiles-prod/terrarium/%d/%d/%d.png'%j); open(f,'wb').write(b)
with ThreadPoolExecutor(8) as p: list(p.map(dl,jobs))
