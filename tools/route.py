"""Race loop: routed on the OSM drivable graph through waypoints -> cache/route.npy (closed, 1 m spacing, smoothed)."""
from common import *
import heapq
from scipy.ndimage import gaussian_filter1d
WP=[(972,-695),(-380,50),(-60,860),(885,-29),(1095,-690)]
def route():
    d,N=load_osm();G={}
    for e in d:
        t=e.get('tags',{})
        if e['type']!='way' or t.get('highway') not in('trunk','primary','secondary','tertiary','trunk_link','primary_link','secondary_link','residential','unclassified'):continue
        ow=t.get('oneway')=='yes' or t.get('junction')=='roundabout';w={'residential':2,'unclassified':2}.get(t['highway'],1)
        if t['highway']=='trunk': w=1.6
        for a,b in zip(e['nodes'],e['nodes'][1:]):
            L=np.linalg.norm(N[a]-N[b])*w;G.setdefault(a,[]).append((b,L));G.setdefault(b,[])
            if not ow:G[b].append((a,L))
    ids=list(G);P=np.array([N[i]for i in ids]);out=[]
    near=[ids[np.argmin(np.hypot(*(P-w).T))] for w in WP]
    for a,b in zip(near,near[1:]+near[:1]):
        D={a:0};pr={};q=[(0,a)]
        while q:
            c,u=heapq.heappop(q)
            if u==b:break
            if c>D[u]:continue
            for v,l in G[u]:
                if c+l<D.get(v,1e18):D[v]=c+l;pr[v]=u;heapq.heappush(q,(c+l,v))
        assert b in D,(N[a],N[b]);p=[b]
        while p[-1]!=a:p.append(pr[p[-1]])
        out+=p[::-1][:-1];print(N[a],N[b],round(D[b]))
    p=np.array([N[i]for i in out]+[N[out[0]]])
    s=np.r_[0,np.cumsum(np.hypot(*np.diff(p,axis=0).T))];n=int(s[-1]);g=np.arange(n)*s[-1]/n
    q=np.stack([np.interp(g,s,p[:,k])for k in(0,1)],1)
    return gaussian_filter1d(q,6,axis=0,mode='wrap')
if __name__=='__main__':
    r=route();np.save('cache/route.npy',r);print('loop',len(r),'m')
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    z=np.load('cache/sfm.npz');plt.figure(figsize=(11,9));plt.plot(*z['C'][:,:2].T,'.',ms=2);plt.plot(*r.T,'r');plt.axis([-900,1500,-1000,1300]);plt.savefig(sys.argv[1],dpi=80)
