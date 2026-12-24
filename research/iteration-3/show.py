import json,sys
for l in open(sys.argv[1]):
    try: r=json.loads(l)
    except Exception: print('ERR',l[:200]); continue
    print(f"{r['method'][:34]:34s} k={r['topics']:4d} size {r['size_med']}/{r['size_max']} out {r['unassigned']:.0%} | nn {r['nn']:.3f} ({r['nn']/r['nn_kmeans_same_k']:.0%} of km) | cat {r['cat_ami']:.3f} (km {r['cat_ami_kmeans']:.3f}) |"+(f" coauth {r['coauthor']:.3f} (km {r['coauthor_kmeans']:.3f}) |" if 'coauthor' in r else '')+f" kept {r['kept']:.0%} | ev {r.get('events_2nd_half')} | {r['sec']}s")
