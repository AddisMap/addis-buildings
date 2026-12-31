"""Shared geometry/IO for the build scripts. Local frame: metres east (x), north (y) of ORIGIN."""
import json,os,sys,math,zlib,urllib.request,urllib.parse,time
import numpy as np
from concurrent.futures import ThreadPoolExecutor
ROOT=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..');os.chdir(ROOT)
ORIGIN=(38.7820,8.9945);KX,KY=109959.,110600.
BBOX=(38.7655,8.9820,38.7985,9.0072)            # playable area W,S,E,N
def xy(lon,lat): return (np.asarray(lon)-ORIGIN[0])*KX,(np.asarray(lat)-ORIGIN[1])*KY
def get(url,hdr={},tries=4):
    for i in range(tries):
        try: return urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'Claude',**hdr}),timeout=60).read()
        except Exception as e: err=e;time.sleep(1.5*(i+1))
    raise err
def graph(path,**q):
    return json.loads(get('https://graph.mapillary.com/'+path+'?'+urllib.parse.urlencode(q),{'Authorization':'OAuth '+open('.mapillary').read().strip()}))
def pmap(f,xs,n=12):
    with ThreadPoolExecutor(n) as p: return list(p.map(f,xs))
def rodrigues(r):
    r=np.asarray(r,float);t=np.linalg.norm(r)
    if t<1e-12:return np.eye(3)
    k=r/t;K=np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]])
    return np.eye(3)+math.sin(t)*K+(1-math.cos(t))*K@K
def load_osm():
    d=json.load(open('cache/osm.json'))['elements']
    N={e['id']:np.array([*xy(e['lon'],e['lat'])],float) for e in d if e['type']=='node'}
    return d,N
def load_images():
    f='cache/images_bbox.json'
    if not os.path.exists(f):
        im=[i for i in json.load(open('cache/images.json')) if 'computed_rotation' in i and 'computed_geometry' in i and 'camera_type' in i and BBOX[0]<=i['computed_geometry']['coordinates'][0]<=BBOX[2] and BBOX[1]<=i['computed_geometry']['coordinates'][1]<=BBOX[3]]
        json.dump(im,open(f,'w'))
    im=json.load(open(f))
    for i in im:
        i['x'],i['y']=map(float,xy(*i['computed_geometry']['coordinates']));i['z']=i.get('computed_altitude',0);i['pano']=i['camera_type'] in('spherical','equirectangular')
    return im
