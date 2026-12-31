"""Plain, sharp fronts: the walls tidy.py has kept, nothing else, carrying the panoramas at full sharpness.
relief.py k.. | all -> cache/chunk/<k>/relief.{npz,png}. Order: chunk.py, tidy.py, relief.py, solids.py, export.py"""
from chunk import *
import chunk as Q
from tidy import walls
def prep(cams):
    for c in cams:
        c['img']=cv2.imread(pano_path(c['id']));L=c['lab']=c['d']['L'].copy();ego=ego_mask(c['id'],L.shape);L[ego]=CAR[0]
        b=np.maximum(cv2.dilate(np.isin(L,(5,6,7,SKY,*PEOPLE,*CAR)).astype('u1')*255,np.ones((5,5))),cv2.dilate((L==VEG).astype('u1')*255,np.ones((9,9))));c['bad']=b;c['m']=tone(c['img']);c['ego']=ego
    gm=np.median([c['m'] for c in cams]);rd=np.median(np.concatenate([c['img'][::8,::8][cv2.resize(((c['lab']==0)&~c['ego']).astype('u1'),(720,360),interpolation=0)>0]*np.clip(gm/c['m'],.8,1.25) for c in cams]),0);wb=np.clip((np.array([118.,120.,122.])/rd)**.8,.6,1.5)     # same tone as chunk.py
    for c in cams:c['gain']=(np.clip(gm/c['m'],.8,1.25)*wb).astype('f4')
def shown(pl,cams):
    """walls some photo has a view of; the rest stands behind others and would only take room in the picture"""
    v,f=plane_mesh(pl);sce=o3d.t.geometry.RaycastingScene();sce.add_triangles(o3d.core.Tensor(v.astype('f4')),o3d.core.Tensor(f.astype('u4')));out=[]
    for x in pl:
        c,d,n,u0,gz,g,mk=x;i,j=np.nonzero(mk[::3,::3]);p=np.c_[c+(u0+i[:,None]*3*g+g/2)*d,gz+j*3*g+g/2].astype('f4');see=np.zeros(len(p),bool)
        if not len(p):continue
        for q in cams:
            w=q['C'].astype('f4')-p;l=np.linalg.norm(w,axis=1);w/=l[:,None];see|=(np.abs(w[:,:2]@n)>.12)&~sce.test_occlusions(o3d.core.Tensor(np.concatenate([p+w*1.2,w],1).astype('f4')),tfar=1e4).numpy()
        if see.mean()>.1 and see.sum()*(3*g)**2>5:out.append(x)
    return out
def main(k):
    t0=time.time();a,cams,p=load(k);G=ground(a,cams,p);prep(cams);out=f'cache/chunk/{k}/relief';al=walls(k)
    pl=shown(al,cams) if al else []
    if not pl:print(k,'no walls');return
    v,f=plane_mesh(pl);Q.TEX=4096;Q.NEAR=1.2;Q.PLN[:]=pl;P3,F_,uv,tex=Q.bake(o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(v),o3d.utility.Vector3iVector(f.astype('i4'))),cams);i,t=st(P3)
    np.savez_compressed(out+'.npz',v=np.c_[P3[:,:2],P3[:,2]-G(ds(i,a),t)],f=F_,uv=uv);cv2.imwrite(out+'.png',tex);print(k,'walls',len(pl),'of',len(al),'tris',len(F_),round(time.time()-t0),'s',flush=True)
if __name__=='__main__':
    cv2.setNumThreads(4);K=sys.argv[1:]
    for k in [k for k,c in enumerate(PL['chunks']) if c] if K==['all'] else map(int,K):main(k)
