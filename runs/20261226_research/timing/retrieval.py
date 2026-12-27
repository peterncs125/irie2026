"""Four-pass retrieval timing following src/timing.py with the study's cached rewrites."""
import json,sys,time,pickle,os
import torch,numpy as np
from bench import gpu
from src.common.paths import CACHE
from src.task1 import data
from src.task1.experts.audio_models import MODELS
from src.task1.experts.rank import ClipIndex
from src.task1.query.text import query_pieces
from src.task1.experts.caption_index import post_text
from src.common.text_embed import DEFAULT_EMBEDDER,_embedder
from src.task1.learning import ltr,adapter
from src.task1.learning.features import FeatureBuilder
from pathlib import Path
import yaml,csv
from src.timing import AUDIO_TAGS,AUDIO_CAPTION_TAGS
phase=sys.argv[1]
tags=AUDIO_TAGS[:2] if phase=='clap' else AUDIO_TAGS[2:]
corpus=data.load_corpus()
ids=corpus.sound_id.tolist()
queries=list(data.load_queries('test').head(10).itertuples())
names=['Qwen2.5-7B-Instruct_v2','Qwen4_Q8_v2','Qwen38_Q8_v2','MuseGlimmer15_30B_Q8_low_v2']
rws=[json.loads((CACHE/'text/rewrites'/f'{name}.json').read_text()) for name in names]
cfg=yaml.safe_load(Path('configs/audio_final.yaml').read_text())
train=data.load_queries("train")
qids=train.query_id.tolist()
labels=data.load_qrels()
folder=Path(sys.argv[2])
folder.mkdir(exist_ok=True,parents=True)
if phase=="fit":
    weights=[]
    held=[]
    test=data.load_queries("test")
    for name in names:
        b=FeatureBuilder(dict(cfg,rewrite_tag=name))
        fs=cfg["features"]
        def X(frame):
            return ltr.stack_features(b.build(frame,fs),fs)
        model=ltr.fit(X(train),qids,labels,{q:i for i,q in enumerate(ids)},seed=0,**cfg['ltr'])
        held.append(ltr.predict(model,X(test)))
        weights.append(model.coef_[0])
    expected=list(csv.DictReader(open(Path(__file__).resolve().parents[1]/"open_comparison/7b_lab_dense_glimmer/average.csv")))
    for q,r,row in zip(test.query_id,expected,np.mean(held,axis=0),strict=True):
        assert r['query_id']==q and r['sound_ids'].split()==[ids[i] for i in np.argsort(-row)[:10]],q
    print("Reproduced",len(expected),"top 10 lists")
    np.save(folder/'w.npy',np.stack(weights))
    sys.exit()
models={t:MODELS[t]() for t in tags}
idx={t:ClipIndex({i:np.load(CACHE/'audio'/t/f'{i}.npy') for i in ids}) for t in tags}
if phase=='pe':
    bge=_embedder(DEFAULT_EMBEDDER)
    docs=[]
    for tag in AUDIO_CAPTION_TAGS:
        v=pickle.loads((CACHE/'text'/f'bge-m3_captions_{tag}.pkl').read_bytes())
        docs.append(np.stack([v[i] for i in ids]))
    dur=np.log1p(corpus.duration_s.to_numpy())
maps={}
for name in names:
    for tag in tags:
        embs=pickle.loads((CACHE/'text'/f'{tag}_rewrite+title_query_{name}.pkl').read_bytes())
        q=adapter.query_vectors(embs,qids)
        targets=adapter.targets(q,qids,labels,idx[tag])
        maps[name,tag]=adapter.fit(q,targets,cfg['adapter']['lam'])
if phase=='pe':
    w=np.load(folder/'w.npy')
    saved=np.load(folder/'clap.npy')
outputs=[]
for j,r in enumerate([queries[0],*queries]):
    torch.cuda.synchronize()
    t0=time.perf_counter()
    scores=[]
    for i,(name,rw) in enumerate(zip(names,rws)):
        lines=rw[r.query_id]
        feats=[] if phase=='clap' else list(saved[j,i])
        for tag,m in models.items():
            a,b=[m.embed_text(query_pieces(r.title,r.query,mode,lines)) for mode in ['rewrite','rewrite+title_query']]
            moved=adapter.adapt(adapter.query_vectors({r.query_id:b},[r.query_id]),maps[name,tag])
            feats.extend(idx[tag].clip_scores(x) for x in [a,b,moved])
        if phase=='pe':
            e=bge.encode([post_text(r.title,r.query),' '.join(lines)],normalize_embeddings=True)
            for d in docs:feats.extend([d@e[0],d@e[1]])
            feats.append(dur)
            scores.append(w[i]@ltr.zscore_rows(np.stack(feats)))
        else:
            scores.append(np.stack(feats))
    if phase=='pe':
        top=np.argsort(-np.mean(scores,axis=0))[:10]
    else:outputs.append(scores)
    torch.cuda.synchronize()
    print('TIMING',r.query_id,time.perf_counter()-t0,gpu(os.getpid())[0],flush=True)
if phase=='clap':np.save(folder/'clap.npy',np.array(outputs))
