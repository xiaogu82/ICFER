import os, gc, pickle, chardet
import numpy as np
import pandas as pd
import torch, torch.nn as nn
from collections import Counter, defaultdict
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, AutoModel
from tqdm import tqdm
import config as C

def read_csv(path):
    with open(path, "rb") as f:
        enc = chardet.detect(f.read())["encoding"]
    return pd.read_csv(path, encoding=enc)

def get_text(df):
    if C.DATASET == "instacart":
        return df["product_name"].astype(str).tolist()
    cols = ["detail_desc", "colour_group_name", "graphical_appearance_name"]
    return [" ".join(str(df[c].iloc[i]) for c in cols) for i in range(len(df))]

def preprocess():
    out = C.INTERIM
    if C.DATASET == "instacart":
        prod = read_csv(f"{C.RAW_DATA}/products.csv")
        aisles = read_csv(f"{C.RAW_DATA}/aisles.csv")
        depts = read_csv(f"{C.RAW_DATA}/departments.csv")
        orders = read_csv(f"{C.RAW_DATA}/orders.csv")
        op = pd.concat([read_csv(f"{C.RAW_DATA}/order_products__prior.csv"), 
                        read_csv(f"{C.RAW_DATA}/order_products__train.csv")], ignore_index=True)
        
        bad_a = set(aisles[aisles["aisle"].str.lower().isin(["other","missing"])]["aisle_id"])
        bad_d = set(depts[depts["department"].str.lower().isin(["other","missing"])]["department_id"])
        prod = prod[~prod["aisle_id"].isin(bad_a) & ~prod["department_id"].isin(bad_d)].reset_index(drop=True)
        op = op.drop_duplicates(["order_id", "product_id"]).reset_index(drop=True)
        
        orders = orders.sort_values(["user_id", "order_number"]).reset_index(drop=True)
        orders["total"] = orders["user_id"].map(orders.groupby("user_id")["order_number"].max())
        orders = orders[orders["total"] >= C.MIN_ORDERS]
        orders["split"] = "train"
        orders.loc[orders["order_number"] >= orders["total"] - 1, "split"] = "test"
        orders.loc[orders["order_number"] == orders["total"] - 2, "split"] = "valid"
        
        op = op.merge(orders[["order_id", "user_id", "split"]], on="order_id", how="left")
        bad_u = op[op["product_id"].isin(bad_a | bad_d)]["user_id"].unique()
        op = op[~op["user_id"].isin(bad_u)].reset_index(drop=True)
        op["t_dat"] = op["order_id"]

        prod.to_csv(f"{out}/products.csv", index=False)
        for s in ["train", "valid", "test"]:
            op[op["split"] == s].to_csv(f"{out}/op_{s}.csv", index=False)
    else:
        art = pd.read_csv(f"{C.RAW_DATA}/articles.csv")
        tx = pd.read_csv(f"{C.RAW_DATA}/transactions_train.csv")
        cond = art["detail_desc"].notnull() & (art["product_type_no"] != -1)
        prod = art[cond].reset_index(drop=True)
        bad_a = set(art[~cond]["article_id"])
        tx = tx[~tx["article_id"].isin(bad_a)].copy()
        tx["order_id"] = tx.groupby(["t_dat","sales_channel_id","customer_id"]).ngroup()
        cnt = tx.groupby("customer_id")["order_id"].nunique()
        tx = tx[tx["customer_id"].isin(cnt[cnt >= C.MIN_ORDERS].index)].copy()
        
        oi = tx[["customer_id","order_id","t_dat"]].drop_duplicates().sort_values(["customer_id","t_dat","order_id"]).reset_index(drop=True)
        oi["rank"] = oi.groupby("customer_id").cumcount() + 1
        oi["total"] = oi.groupby("customer_id")["order_id"].transform("count")
        oi["split"] = "train"
        oi.loc[oi["rank"] >= oi["total"] - 1, "split"] = "test"
        oi.loc[oi["rank"] == oi["total"] - 2, "split"] = "valid"
        tx = tx.merge(oi[["customer_id","order_id","split"]], on=["customer_id","order_id"], how="left")
        tx = tx.rename(columns={"customer_id":"user_id", "article_id":"product_id"})
        
        prod.to_csv(f"{out}/products.csv", index=False)
        for s in ["train", "valid", "test"]:
            tx[tx["split"] == s].to_csv(f"{out}/op_{s}.csv", index=False)

def remap_and_embed():
    prod = pd.read_csv(f"{C.INTERIM}/products.csv").sort_values("product_id").reset_index(drop=True)
    prod["new_product_id"] = prod.index
    m = dict(zip(prod["product_id"], prod["new_product_id"]))
    for s in ["train", "valid", "test"]:
        df = pd.read_csv(f"{C.INTERIM}/op_{s}.csv")
        df["new_product_id"] = df["product_id"].map(m).astype(int)
        df.to_csv(f"{C.PROCESSED}/op_{s}.csv", index=False)
    prod.to_csv(f"{C.PROCESSED}/products.csv", index=False)

    texts, pids = get_text(prod), prod["new_product_id"].tolist()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(C.BERT_MODEL)
    bert = AutoModel.from_pretrained(C.BERT_MODEL).to(dev).eval()

    emb = {}
    with torch.no_grad():
        for i in range(0, len(texts), 64):
            inp = tok(texts[i:i+64], return_tensors="pt", padding=True, truncation=True, max_length=C.BERT_MAX_LEN).to(dev)
            h = bert(**inp).last_hidden_state
            mk = inp["attention_mask"].unsqueeze(-1).float()
            e = (h * mk).sum(1) / mk.sum(1).clamp(min=1e-9)
            for p, v in zip(pids[i:i+64], e.cpu()): emb[p] = v
    X = torch.stack([emb[p] for p in pids])

    class AE(nn.Module):
        def __init__(self):
            super().__init__()
            self.e = nn.Sequential(nn.Linear(768, 256), nn.ReLU(), nn.Linear(256, C.D))
            self.d = nn.Sequential(nn.Linear(C.D, 256), nn.ReLU(), nn.Linear(256, 768))
        def forward(self, x): return self.e(x), self.d(self.e(x))

    ae = AE().to(dev)
    opt = torch.optim.Adam(ae.parameters(), lr=1e-3)
    for _ in range(10):
        for (b,) in DataLoader(TensorDataset(X), batch_size=256, shuffle=True):
            b = b.to(dev); z, r = ae(b)
            loss = nn.MSELoss()(r, b)
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad(): Z, _ = ae(X.to(dev))
    torch.save(Z.cpu(), f"{C.CACHE}/product_emb.pt")

def cooccurrence():
    op = pd.read_csv(f"{C.PROCESSED}/op_train.csv")
    pc = Counter()
    for _, ps in tqdm(op.groupby("order_id")["new_product_id"], desc="Cooc"):
        ps = sorted(set(ps.tolist()))
        for i in range(len(ps)):
            for j in range(i+1, len(ps)):
                pc[(ps[i], ps[j])] += 1; pc[(ps[j], ps[i])] += 1
    with open(f"{C.CACHE}/pair_counts.pkl", "wb") as f: pickle.dump(dict(pc), f)

def p_sta_full():
    op = pd.read_csv(f"{C.PROCESSED}/op_train.csv")
    prod = pd.read_csv(f"{C.PROCESSED}/products.csv")
    N = len(prod)
    with open(f"{C.CACHE}/pair_counts.pkl", "rb") as f: pc = pickle.load(f)

    buy = op.groupby("new_product_id")["order_id"].nunique().to_dict()
    T = op["order_id"].nunique()
    buy_arr = np.zeros(N, dtype=np.float32)
    for p, c in buy.items(): buy_arr[p] = c

    pairs = np.array(list(pc.keys()), dtype=np.int64)
    cnts = np.array(list(pc.values()), dtype=np.float32)
    xa, ya = pairs[:, 0], pairs[:, 1]
    
    # Full RR calculation
    rr = (cnts / (buy_arr[ya] + 1)) / ((buy_arr[xa] + 1 - cnts) / (T + 1 - buy_arr[ya]))
    log_rr = np.log(rr + 1e-9)
    x2y, y2x = defaultdict(list), defaultdict(list)
    for y, x, lr in zip(ya.tolist(), xa.tolist(), log_rr.tolist()):
        x2y[x].append((y, lr)); y2x[y].append((x, lr))

    pid2tok = {}
    for i, txt in enumerate(get_text(prod)):
        pid2tok[int(prod.iloc[i]["new_product_id"])] = set(txt.lower().split())
    def jac(a, b):
        A_, B_ = pid2tok.get(a, set()), pid2tok.get(b, set())
        u = len(A_ | B_); return 0.0 if u == 0 else len(A_ & B_) / u
    
    # Jaccard cache
    cache = {}
    for x in tqdm(range(N), desc="Jaccard"):
        same = [p for p, c in zip(prod["new_product_id"], prod[C.CATEGORY_COL]) if c == prod[C.CATEGORY_COL].iloc[x] and p != x][:C.K_SIM]
        if not same: continue
        ps = [(p, jac(p, x)) for p in same]; ps = [(p, j) for p, j in ps if j > 0]
        if ps: 
            s = sum(j for _, j in ps); cache[x] = [(p, j/s) for p, j in ps]

    dedup = {}
    def add(y, x, p):
        k = (y, x)
        if k in dedup:
            if p > dedup[k]: dedup[k] = p
        else: dedup[k] = p

    sig = lambda z: 1.0 / (1.0 + np.exp(-np.clip(z / C.TAU_SIG, -50, 50)))

    for i in tqdm(range(len(ya)), desc="Direct"):
        add(int(ya[i]), int(xa[i]), sig(log_rr[i]))
    for x in tqdm(np.unique(xa).tolist(), desc="X-Side"):
        for xp, w in cache.get(x, []):
            for y, lr in x2y.get(xp, []):
                if y != x: add(y, x, sig(w * lr))
    for y in tqdm(np.unique(ya).tolist(), desc="Y-Side"):
        for yp, w in cache.get(y, []):
            for x, lr in y2x.get(yp, []):
                if x != y: add(y, x, sig(w * lr))

    keys_y = np.array([k[0] for k in dedup], dtype=np.int32)
    keys_x = np.array([k[1] for k in dedup], dtype=np.int32)
    p_sta = np.array(list(dedup.values()), dtype=np.float32)
    
    emb = torch.load(f"{C.CACHE}/product_emb.pt", weights_only=False).numpy()
    p_sem = []
    for i in range(0, len(keys_y), 1000000):
        u, v = emb[keys_y[i:i+1000000]], emb[keys_x[i:i+1000000]]
        p_sem.append(np.exp(-np.sum((u-v)**2, axis=1) / (2 * C.GAMMA**2)))
    p_sem = np.concatenate(p_sem)
    
    final_p = C.ALPHA * p_sta + (1 - C.ALPHA) * p_sem
    np.savez(f"{C.CACHE}/final_p.npz", keys_y=keys_y, keys_x=keys_x, final_p=final_p)

if __name__ == "__main__":
    preprocess()
    remap_and_embed()
    cooccurrence()
    p_sta_full()