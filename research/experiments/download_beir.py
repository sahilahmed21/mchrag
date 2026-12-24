import sys; from huggingface_hub import snapshot_download, HfApi
p=[f'{d}/*' for d in sys.argv[2:]]
for s in HfApi().list_repo_tree('CohereLabs/beir-embed-english-v3',repo_type='dataset',path_in_repo=sys.argv[2],recursive=True): print(s.path,getattr(s,'size',None),flush=True)
print(snapshot_download('CohereLabs/beir-embed-english-v3',repo_type='dataset',allow_patterns=p,local_dir=sys.argv[1]))
