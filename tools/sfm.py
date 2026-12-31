"""Download panorama SfM clusters -> cache/sfm.npz (points xyz, camera poses), all in the local frame."""
from common import *
os.makedirs('cache/sfm',exist_ok=True)
im={i['id']:i for i in load_images()}
T={(i['sequence'],i['captured_at']+d):k for k,i in im.items() if i['pano'] for d in(-1,0,1)}  # shot keys are not image ids: match by time
C={i['sfm_cluster']['id']:i['sfm_cluster']['url'] for i in im.values() if i['pano']}
def f(c):
    p=f'cache/sfm/{c}.json'
    if not os.path.exists(p):
        try:b=zlib.decompress(get(C[c]))
        except Exception as e: return c+str(e)[:80]
        open(p,'wb').write(b)
print([e for e in pmap(f,list(C),16) if e])
pts,pc,cam=[],[],[]
for ci,c in enumerate(C):
    if not os.path.exists(f'cache/sfm/{c}.json'):continue
    for r in json.load(open(f'cache/sfm/{c}.json')):
        a=r['reference_lla'];o=np.array([*xy(a['longitude'],a['latitude']),a.get('altitude',0)])
        if r['points']:
            p=np.array([v['coordinates'] for v in r['points'].values()])+o;pts.append(p);pc.append(np.full(len(p),ci))
        for s in r['shots'].values():
            k=T.get((s['skey'],round(s['capture_time']*1000)))
            if not k: continue
            R=rodrigues(s['rotation']);cam.append((k,ci,*(-R.T@np.array(s['translation'])+o),*R.ravel()))
np.savez('cache/sfm.npz',pts=np.concatenate(pts).astype('f4'),pc=np.concatenate(pc),id=np.array([c[0] for c in cam]),cc=np.array([c[1]for c in cam]),C=np.array([c[2:5]for c in cam]),R=np.array([c[5:]for c in cam]).reshape(-1,3,3))
print(sum(map(len,pts)),len(cam),len({c[0] for c in cam}))
