"""Fine-tune CLAP's text side on the train labels, so queries land near the audio judges accepted.

The audio side stays frozen, so the cached window embeddings are reused and only text is
trained. For each train query, the model scores every corpus clip the same way ranking
does (text pieces vs each clip's best window, averaged over pieces) and is trained with a
softmax over the whole corpus: relevant clips (weighted by grade) should outscore all others,
including the clips judges rejected.

To limit overfitting on 279 queries, only the last `layers` RoBERTa layers, the pooler
and the projection are trained, for a few epochs at a small learning rate.

Optional pre-training (pretrain_epochs > 0): before the labels are used, the text side is
first trained on synthetic pairs, each LLM-written forum-style request (doc2query.py) with
the clip it was written for, about 11,000 pairs in the users' style. It uses no labels, so
it runs once and every fold starts from the pre-trained model.
Train-query embeddings are out-of-fold: each fold's queries are embedded by a model
fine-tuned on the other folds only. Test queries use a model fine-tuned on all train queries.
Results are cached in cache/text/finetune_<key>.pkl.
"""
import copy
import hashlib
import json
import pickle

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import KFold

from src.paths import CACHE

DEFAULTS = {"layers": 2, "lr": 1e-5, "proj_lr": 1e-4, "epochs": 3, "tau": 0.05, "batch": 8,
            "folds": 5, "seed": 0, "pretrain_epochs": 0, "pretrain_d2q_tag": None}


class TextTrainer:
    def __init__(self, clap, index, cfg):
        """clap: laion_clap.CLAP_Module; index: ClipIndex with the frozen audio windows."""
        self.clap, self.cfg = clap, cfg
        self.net = clap.model
        self.device = next(self.net.parameters()).device
        self.windows = torch.tensor(index.matrix, dtype=torch.float32, device=self.device)
        self.owner = torch.tensor(np.repeat(np.arange(len(index.ids)), index.counts), device=self.device)
        self.n_clips = len(index.ids)
        self.pos = {s: i for i, s in enumerate(index.ids)}
        # Snapshot of the text side, restored before each fold so folds start from the same CLAP.
        self.initial = {k: copy.deepcopy(v.state_dict()) for k, v in self._text_modules().items()}

    def _text_modules(self):
        return {"branch": self.net.text_branch, "proj": self.net.text_projection}

    def _reset(self):
        for k, m in self._text_modules().items():
            m.load_state_dict(self.initial[k])

    def encode(self, texts):
        """(len(texts), D) normalised text embeddings, with gradients when training."""
        tokens = self.clap.tokenize(texts, padding="max_length", truncation=True, max_length=77,
                                    return_tensors="pt")
        return F.normalize(self.net.encode_text(dict(tokens), device=self.device), dim=-1)

    def clip_scores(self, piece_embs):
        """(n_pieces, D) -> (n_clips,): best window per clip, averaged over pieces (as in ranking)."""
        sims = piece_embs @ self.windows.T  # (P, n_windows)
        best = torch.full((sims.shape[0], self.n_clips), -2.0, device=self.device)
        best = best.scatter_reduce(1, self.owner.expand(sims.shape[0], -1), sims, "amax")
        return best.mean(dim=0)

    def _trainable(self):
        """Freeze the text side except the last layers, the pooler and the projection."""
        branch = self.net.text_branch
        for p in self.net.parameters():
            p.requires_grad = False
        late = list(branch.encoder.layer[-self.cfg["layers"]:]) + [branch.pooler]
        enc = [p for m in late for p in m.parameters()]
        proj = list(self.net.text_projection.parameters())
        for p in enc + proj:
            p.requires_grad = True
        return [{"params": enc, "lr": self.cfg["lr"]}, {"params": proj, "lr": self.cfg["proj_lr"]}]

    def pretrain(self, requests, epochs):
        """Train on (pseudo-request, its own clip) pairs, then make that the starting point.

        requests: {sound_id: [request, ...]} from doc2query.py.
        """
        pieces = {f"{s}#{i}": [t] for s, ts in requests.items() for i, t in enumerate(ts)}
        qrels = {k: {k.split("#")[0]: 1} for k in pieces}
        self.train(pieces, qrels, epochs=epochs)
        self.initial = {k: copy.deepcopy(v.state_dict()) for k, v in self._text_modules().items()}

    def train(self, pieces, qrels, epochs=None):
        """pieces: {query_id: [text, ...]} for the training queries."""
        self._reset()
        opt = torch.optim.AdamW(self._trainable(), weight_decay=0.01)
        rng = np.random.default_rng(self.cfg["seed"])
        qids = [q for q in pieces if any(r > 0 for r in qrels.get(q, {}).values())]
        self.net.train()
        for _ in range(self.cfg["epochs"] if epochs is None else epochs):
            order = rng.permutation(len(qids))
            for i in range(0, len(order), self.cfg["batch"]):
                loss = 0.0
                for qi in order[i:i + self.cfg["batch"]]:
                    q = qids[qi]
                    logp = F.log_softmax(self.clip_scores(self.encode(pieces[q])) / self.cfg["tau"], dim=0)
                    rel = [(self.pos[s], r) for s, r in qrels[q].items() if r > 0]
                    w = torch.tensor([r for _, r in rel], dtype=torch.float32, device=self.device)
                    loss = loss - (w * logp[[c for c, _ in rel]]).sum() / w.sum()
                opt.zero_grad()
                (loss / self.cfg["batch"]).backward()
                opt.step()
        self.net.eval()

    @torch.no_grad()
    def embed(self, pieces):
        return {q: self.encode(t).float().cpu().numpy() for q, t in pieces.items()}


def finetuned_embeddings(index, pieces_by_split, qrels, cfg):
    """{split: {query_id: (n_pieces, D)}}: out-of-fold for train, all-train model for others."""
    from src.task1.clap import load_clap

    cfg = {**DEFAULTS, **(cfg or {})}
    key = hashlib.md5(json.dumps([cfg, {s: sorted(p.items()) for s, p in pieces_by_split.items()}],
                                 sort_keys=True).encode()).hexdigest()[:12]
    path = CACHE / "text" / f"finetune_{key}.pkl"
    if path.exists():
        return pickle.loads(path.read_bytes())

    torch.manual_seed(cfg["seed"])
    trainer = TextTrainer(load_clap(), index, cfg)
    if cfg["pretrain_epochs"]:
        from src.task1.doc2query import load_requests
        trainer.pretrain(load_requests(cfg["pretrain_d2q_tag"]), cfg["pretrain_epochs"])
    train = pieces_by_split["train"]
    qids = list(train)
    out = {"train": {}}
    for tr, held in KFold(cfg["folds"], shuffle=True, random_state=cfg["seed"]).split(qids):
        trainer.train({qids[i]: train[qids[i]] for i in tr}, qrels)
        out["train"].update(trainer.embed({qids[i]: train[qids[i]] for i in held}))
    trainer.train(train, qrels)
    for split, pieces in pieces_by_split.items():
        if split != "train":
            out[split] = trainer.embed(pieces)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(pickle.dumps(out))
    return out
