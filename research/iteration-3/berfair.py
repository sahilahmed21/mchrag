import sys,glob; from bench import *; W=sys.argv[1]; X=np.load(W+'/data/bge.npy').astype('f4'); nn=neigh(X)
for f in sorted(glob.glob(W+'/data/bge_lab_bertopic*.npy')):
    w=np.load(f); k=w.max()+1; ok=w>=0; ref=km(X,k); C=nrm(np.stack([X[w==j].sum(0) for j in range(k)])); full=np.where(ok,w,(X@C.T).argmax(1))
    print(f.rsplit('_',1)[1],'topics',k,'unassigned %.0f%%'%(100*(~ok).mean()),'| assigned papers only: BERTopic %.3f, k-means on the same papers %.3f'%(same(w,nn),same(np.where(ok,ref,-1),nn)),'| outliers put in nearest topic, all papers: BERTopic %.3f, k-means %.3f'%(same(full,nn),same(ref,nn)))
