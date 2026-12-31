"""Snap SfM clusters onto the OSM route, assign one cluster per 48 m chunk, pick panoramas -> cache/plan.json"""
from common import *
from scipy.spatial import cKDTree
CH=48
def frame():
    r=np.load('cache/route.npy');t=np.roll(r,-3,0)-np.roll(r,3,0);t/=np.hypot(*t.T)[:,None];return r,t
def main():
    r,t=frame();nrm=np.stack([t[:,1],-t[:,0]],1)           # right-hand normal
    z=np.load('cache/sfm.npz');T=cKDTree(r);A={};S={}
    for c in np.unique(z['cc']):
        k=np.where(z['cc']==c)[0];C=z['C'][k,:2];R=z['R'][k];th=0.;o=C.mean(0);sh=np.zeros(2)
        d,i=T.query(C);
        if len(k)<8 or np.median(d)>70:continue
        fwd=R[:,2,:2]                                      # camera z axis in world; car heading only up to a yaw offset
        q=np.argsort(z['id'][k]);span=np.ptp((C-o)@t[i[len(i)//2]])
        if span<15:continue
        for _ in range(15):
            X=(C-o)@np.array([[math.cos(th),math.sin(th)],[-math.sin(th),math.cos(th)]])+o+sh;d,i=T.query(X)
            e=((X-r[i])*nrm[i]).sum(1);J=np.stack([nrm[i][:,0],nrm[i][:,1],(-(X-o-sh)[:,1]*nrm[i][:,0]+(X-o-sh)[:,0]*nrm[i][:,1])],1)
            w=np.diag([.5,.5,3000.]);dx=-np.linalg.solve(J.T@J+w,J.T@e);sh+=dx[:2];th+=dx[2]
        res=np.abs(e).mean()
        if abs(th)>.12 or np.hypot(*sh)>75 or res>3:print('skip',c,len(k),round(th,3),sh.round(1),round(res,2));continue
        A[int(c)]=dict(th=th,o=o.tolist(),sh=sh.tolist());S[int(c)]=(k,i,np.abs(e))
    ch=[]
    for a in range(0,len(r),CH):
        best=None
        for c,(k,i,e) in S.items():
            m=(i>=a-6)&(i<a+CH+6)
            if m.sum()<4:continue
            cov=len(np.unique((i[m]-a)//4));wide=len(np.unique((i[(i>a-30)&(i<a+CH+30)]-a)//4))
            v=cov*3+wide-e[m].mean()
            if best is None or v>best[0]:best=(v,c,cov)
        if best is None or best[2]<6:ch.append(None);continue
        k,i,e=S[best[1]];sel=[]
        for g in range(a-26,a+CH+27,5):
            j=np.argmin(np.abs(i-g))
            if abs(i[j]-g)<3 and int(k[j]) not in sel:sel.append(int(k[j]))
        ch.append(dict(a=a,c=best[1],cams=sel))
    json.dump(dict(align=A,chunks=ch),open('cache/plan.json','w'))
    print('aligned',len(A),'chunks',len(ch),'covered',sum(c is not None for c in ch),'panos',len({x for c in ch if c for x in c['cams']}))
    print(''.join('.' if c is None else '#' for c in ch))
if __name__=='__main__':main()
