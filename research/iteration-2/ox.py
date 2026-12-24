import numpy as np,onnxruntime as ort,time; from tokenizers import Tokenizer
class Ox:
    def __init__(s,d,cls,L=256,th=8):
        s.t=Tokenizer.from_file(d+'/tokenizer.json'); s.t.enable_truncation(L); s.t.no_padding(); o=ort.SessionOptions(); o.intra_op_num_threads=th; s.m=ort.InferenceSession(d+'/int8.onnx',o,providers=['CPUExecutionProvider']); s.cls=cls; s.inp={i.name for i in s.m.get_inputs()}
    def enc(s,T,bs=16):
        e=s.t.encode_batch(T); o=np.argsort([len(x.ids) for x in e]); R=np.zeros((len(T),384),'f4')
        for a in range(0,len(o),bs):
            b=o[a:a+bs]; L=max(len(e[i].ids) for i in b); I=np.zeros((len(b),L),'i8'); M=I.copy()
            for r,i in enumerate(b): n=len(e[i].ids); I[r,:n]=e[i].ids; M[r,:n]=1
            f={'input_ids':I,'attention_mask':M,'token_type_ids':np.zeros_like(I)}; h=s.m.run(None,{k:v for k,v in f.items() if k in s.inp})[0]
            v=h[:,0] if s.cls else (h*M[...,None]).sum(1)/M.sum(1,keepdims=True); R[b]=v/np.linalg.norm(v,axis=1,keepdims=True)
        return R
