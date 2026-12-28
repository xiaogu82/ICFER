import os
import math
import pickle
import random
import gc
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import config as C

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)

def _load_emb():
    return torch.load(f"{C.CACHE}/product_emb.pt", weights_only=False).float()

def _build_user(df):
    out = {}
    for u, g in df.groupby("user_id"):
        out[u] = {
            "item_ids": g["new_product_id"].astype(int).tolist(),
            "order_ids": g["order_id"].astype(int).tolist()
        }
    return out

# ================= Model =================
class DualAttention(nn.Module):
    def __init__(self, item_emb, comp_emb):
        super().__init__()
        self.item_embeddings = nn.Parameter(item_emb.clone())
        self.comp_embeddings = nn.Parameter(comp_emb.clone())
        self.dim = C.D
        self.pos = nn.Embedding(C.MAX_SEQ_LEN, self.dim)
        
        self.W_Q1 = nn.Linear(self.dim, self.dim)
        self.W_K1 = nn.Linear(self.dim, self.dim)
        self.W_V1 = nn.Linear(self.dim, self.dim)
        
        self.W_Q2 = nn.Linear(self.dim, self.dim)
        self.W_K2 = nn.Linear(self.dim, self.dim)
        self.W_V2 = nn.Linear(self.dim, self.dim)
        
        self.ffn = nn.Sequential(
            nn.Linear(self.dim, C.FF_DIM), nn.ReLU(), nn.Linear(C.FF_DIM, self.dim)
        )
        self.ln1 = nn.LayerNorm(self.dim)
        self.ln2 = nn.LayerNorm(self.dim)
        self.drop = nn.Dropout(C.DROPOUT)
        
        self.fuse = nn.Sequential(
            nn.Linear(self.dim * 2, self.dim), nn.ReLU(), 
            nn.Dropout(C.DROPOUT), nn.Linear(self.dim, self.dim)
        )

    def get_item_embeddings(self): return self.item_embeddings
    def get_comp_embeddings(self): return self.comp_embeddings

    def attn(self, Q, K, V, mask, pad):
        Q = Q / math.sqrt(Q.size(-1))
        s = Q @ K.transpose(-2, -1)
        if mask is not None: s = s + mask
        if pad is not None:
            comb = pad.unsqueeze(2) | pad.unsqueeze(1)
            s = s.masked_fill(comb, -1e9)
        return F.softmax(s, dim=-1) @ V

    def forward(self, item_ids, comp_ids, order_ids):
        B, n = item_ids.shape
        pad = item_ids == -1
        pos_emb = self.pos(torch.arange(n, device=DEV)).unsqueeze(0)
        
        ei = self.item_embeddings[item_ids] + pos_emb
        ec = self.comp_embeddings[comp_ids] + pos_emb
        
        mi = torch.triu(torch.ones(n, n, device=DEV) * float("-inf"), 1).unsqueeze(0).expand(B, -1, -1)
        
        causal = torch.tril(torch.ones(n, n, device=DEV)).bool().unsqueeze(0)
        same = (order_ids.unsqueeze(2) == order_ids.unsqueeze(1))
        valid = (~pad.unsqueeze(2)) & (~pad.unsqueeze(1))
        mc = torch.where(causal & same & valid, torch.zeros_like(causal.float()), torch.full_like(causal.float(), -1e9))

        si = self.ln1(self.attn(self.W_Q1(ei), self.W_K1(ei), self.W_V1(ei), mi, pad) + ei)
        fi = self.ln2(self.drop(self.ffn(si)) + si)
        
        st = self.ln1(self.attn(self.W_Q2(fi), self.W_K2(ec), self.W_V2(ec), mc, pad) + fi)
        ft = self.ln2(self.drop(self.ffn(st)) + st)

        us, vp, vm = [], [], []
        for m in range(10, n):
            us.append(self.fuse(torch.cat([fi[:, m-1, :], ft[:, m-1, :]], -1)))
            vp.append(m)
            vm.append((~pad[:, m-1]) & (~pad[:, m]))
            
        if len(us) > 0:
            return torch.stack(us, 1), vp, torch.stack(vm, 1)
        return torch.empty(B, 0, self.dim, device=DEV), [], torch.empty(B, 0, dtype=torch.bool, device=DEV)

# ================= Loss Functions (Pure In-Batch) =================
def seq_bpr_loss(uv, tgt, iemb, vpos, vmask, T=C.TAU_SIG):
    if len(vpos) == 0: return torch.tensor(0.0, device=DEV, requires_grad=True)
    pid = tgt[:, vpos]
    mask = vmask & (pid != -1)
    if not mask.any(): return torch.tensor(0.0, device=DEV, requires_grad=True)
    
    u = uv.reshape(-1, uv.shape[-1])[mask.reshape(-1)]
    p = pid.reshape(-1)[mask.reshape(-1)]
    pe = iemb[p]
    
    sc = F.normalize(u, dim=-1) @ F.normalize(pe, dim=-1).t() / T
    return F.cross_entropy(sc, torch.arange(u.shape[0], device=DEV))

def item_c_loss(a, p, iemb, T=C.TAU_CL):
    aa, pp = F.normalize(iemb[a], dim=-1), F.normalize(iemb[p], dim=-1)
    sc = aa @ pp.t() / T
    return F.cross_entropy(sc, torch.arange(a.shape[0], device=DEV))

def comp_c_loss(a, p, iemb, cemb, T=C.TAU_CL):
    aa, pp = F.normalize(iemb[a], dim=-1), F.normalize(cemb[p], dim=-1)
    sc = aa @ pp.t() / T
    return F.cross_entropy(sc, torch.arange(a.shape[0], device=DEV))

# ================= Datasets =================
class SeqDataset(Dataset):
    def __init__(self, ud):
        self.ud, self.ids = ud, list(ud.keys())
    def __len__(self): return len(self.ids)
    def __getitem__(self, i):
        d = self.ud[self.ids[i]]
        items, orders = d["item_ids"], d["order_ids"]
        if len(items) < C.MAX_SEQ_LEN:
            pad = C.MAX_SEQ_LEN - len(items)
            items, orders = [-1]*pad + items, [-1]*pad + orders
        else:
            items, orders = items[-C.MAX_SEQ_LEN:], orders[-C.MAX_SEQ_LEN:]
        tgt = [-1 if (items[k] == -1 or items[k+1] == -1) else items[k+1] for k in range(len(items)-1)] + [-1]
        return {"item_ids": torch.tensor(items), "order_ids": torch.tensor(orders), "target": torch.tensor(tgt)}
def coll(b): return {k: torch.stack([x[k] for x in b]) for k in b[0]}

class PosDataset(Dataset):
    def __init__(self, pos):
        self.s = [(i, pos[i]) for i in range(len(pos)) if pos[i]]
    def __len__(self): return len(self.s)
    def __getitem__(self, i):
        a, p = self.s[i]
        return a, p[np.random.randint(len(p))]
def coll_pos(b):
    return torch.tensor([x[0] for x in b]), torch.tensor([x[1] for x in b])

# ================= Train & Eval =================
def train_one_seed(seed, tr_dl, p1_dl, p2_dl, p3_dl, pcomp_dl):
    set_seed(seed)
    model = DualAttention(_load_emb(), _load_emb()).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=C.LR)
    
    def cycle(dl):
        while True:
            for b in dl: yield b
    p1_it, p2_it, p3_it, pcomp_it = cycle(p1_dl), cycle(p2_dl), cycle(p3_dl), cycle(pcomp_dl)

    for ep in range(C.EPOCHS):
        model.train()
        for b in tqdm(tr_dl, desc=f"Seed {seed} E{ep+1}"):
            i, o, t = b["item_ids"].to(DEV), b["order_ids"].to(DEV), b["target"].to(DEV)
            uv, vp, vm = model(i, i, o)
            ie, ce = model.get_item_embeddings(), model.get_comp_embeddings()
            
            # 1. Sequence BPR
            loss = seq_bpr_loss(uv, t, ie, vp, vm)
            
            # 2. Item Contrastive (3 ways combined)
            a1, p1 = [x.to(DEV) for x in next(p1_it)]
            a2, p2 = [x.to(DEV) for x in next(p2_it)]
            a3, p3 = [x.to(DEV) for x in next(p3_it)]
            loss_item = item_c_loss(a1, p1, ie) + item_c_loss(a2, p2, ie) + item_c_loss(a3, p3, ie)
            loss = loss + C.LAMBDA_ITEM * loss_item
            
            # 3. Comp Contrastive
            ac, pc = [x.to(DEV) for x in next(pcomp_it)]
            loss = loss + C.LAMBDA_COM * comp_c_loss(ac, pc, ie, ce)
            
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            
    torch.save(model.state_dict(), f"{C.MODELS_DIR}/model_seed{seed}.pt")
    return model

@torch.no_grad()
def evaluate(model):
    model.eval()
    va = pd.read_csv(f"{C.PROCESSED}/op_valid.csv")
    te = pd.read_csv(f"{C.PROCESSED}/op_test.csv")
    df = pd.concat([va, te]).sort_values(["user_id", "order_id"]).reset_index(drop=True)
    ud = _build_user(df)

    samples = []
    for _, d in ud.items():
        items, orders = d["item_ids"], d["order_ids"]
        if len(items) < C.LAST_K + 1: continue
        for pos in range(len(items) - C.LAST_K, len(items)):
            samples.append((items[:pos], orders[:pos], items[pos]))

    U, P, seen = [], [], []
    for pi, po, t in tqdm(samples, desc="Infer", leave=False):
        if len(pi) < C.MAX_SEQ_LEN:
            pad = C.MAX_SEQ_LEN - len(pi)
            pi, po = [-1]*pad + pi, [-1]*pad + po
        else:
            pi, po = pi[-C.MAX_SEQ_LEN:], po[-C.MAX_SEQ_LEN:]
        
        i, o = torch.tensor([pi], device=DEV), torch.tensor([po], device=DEV)
        uv, vp, vm = model(i, i, o)
        if uv.shape[1] > 0:
            U.append(uv[0, -1].cpu())
            P.append(t)
            seen.append(pi)

    U, P = torch.stack(U).to(DEV), torch.tensor(P, device=DEV)
    ieT = model.get_item_embeddings().t().contiguous()
    
    # 需要计算 10 和 20 的截断
    TOP_K = 20 
    h10 = h20 = 0
    nd10 = nd20 = 0.
    r10 = r20 = 0.
    
    N = U.shape[0]
    for s in range(0, N, C.CHUNK_SIZE):
        e = min(s + C.CHUNK_SIZE, N)
        c = e - s
        sc = U[s:e] @ ieT
        
        # Mask seen items
        sm = torch.zeros_like(sc, dtype=torch.bool)
        for i2, sn in enumerate(seen[s:e]):
            sn = [x for x in sn if x != -1]
            if sn: sm[i2, torch.tensor(sn, device=DEV)] = True
        sm[torch.arange(c, device=DEV), P[s:e]] = False
        sc = sc.masked_fill(sm, -1e9)
        
        # Top-20
        _, idx = torch.topk(sc, TOP_K, 1)
        hm = (idx == P[s:e].unsqueeze(1))
        pos = torch.full((c,), TOP_K+1, dtype=torch.float, device=DEV)
        for i2 in range(c):
            nz = hm[i2].nonzero()
            if nz.numel() > 0: pos[i2] = nz[0].item() + 1
            
        # HR@10, 20
        h10 += hm[:, :10].any(1).sum().item()
        h20 += hm[:, :20].any(1).sum().item()
        
        # NDCG@10, 20
        dcg = 1.0 / torch.log2(pos + 1)
        nd10 += dcg.clone().masked_fill(pos > 10, 0).sum().item()
        nd20 += dcg.clone().masked_fill(pos > 20, 0).sum().item()
        
        # MRR@10, 20
        rr = 1.0 / pos
        r10 += rr.clone().masked_fill(pos > 10, 0).sum().item()
        r20 += rr.clone().masked_fill(pos > 20, 0).sum().item()
        
    return {
        "HR@10": h10/N, "HR@20": h20/N,
        "NDCG@10": nd10/N, "NDCG@20": nd20/N,
        "MRR@10": r10/N, "MRR@20": r20/N
    }

def run():
    tr = pd.read_csv(f"{C.PROCESSED}/op_train.csv")
    ud = _build_user(tr)
    tr_dl = DataLoader(SeqDataset(ud), batch_size=C.BATCH_SIZE, shuffle=True, num_workers=4, collate_fn=coll)
    
    with open(f"{C.CACHE}/pos1.pkl", "rb") as f: p1 = pickle.load(f)
    with open(f"{C.CACHE}/pos2.pkl", "rb") as f: p2 = pickle.load(f)
    with open(f"{C.CACHE}/pos3.pkl", "rb") as f: p3 = pickle.load(f)
    with open(f"{C.CACHE}/pos_comp.pkl", "rb") as f: pcomp = pickle.load(f)
    
    p1_dl = DataLoader(PosDataset(p1), batch_size=C.BATCH_SIZE, shuffle=True, collate_fn=coll_pos, drop_last=True)
    p2_dl = DataLoader(PosDataset(p2), batch_size=C.BATCH_SIZE, shuffle=True, collate_fn=coll_pos, drop_last=True)
    p3_dl = DataLoader(PosDataset(p3), batch_size=C.BATCH_SIZE, shuffle=True, collate_fn=coll_pos, drop_last=True)
    pcomp_dl = DataLoader(PosDataset(pcomp), batch_size=C.BATCH_SIZE, shuffle=True, collate_fn=coll_pos, drop_last=True)

    results = []
    for seed in C.SEEDS:
        print(f"\n--- Running Seed {seed} ---")
        model = train_one_seed(seed, tr_dl, p1_dl, p2_dl, p3_dl, pcomp_dl)
        res = evaluate(model)
        results.append(res)
        
        # Print current seed results
        for k, v in res.items():
            print(f"  {k}: {v:.4f}")
            
        del model; gc.collect(); torch.cuda.empty_cache()

    # Print 5-seed average
    print("\n" + "="*50)
    print("5-Seed Average Results:")
    for k in results[0].keys():
        vals = [r[k] for r in results]
        print(f"{k}: {np.mean(vals):.4f} ± {np.std(vals):.4f}")
    print("="*50)

if __name__ == "__main__":
    run()