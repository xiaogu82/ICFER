import os, pickle
import numpy as np
import pandas as pd
from collections import defaultdict
from tqdm import tqdm
import config as C

def get_text(df):
    if C.DATASET == "instacart":
        return df["product_name"].astype(str).tolist()
    cols = ["detail_desc", "colour_group_name", "graphical_appearance_name"]
    return [" ".join(str(df[c].iloc[i]) for c in cols) for i in range(len(df))]

def select_pos_samples():
    prod = pd.read_csv(f"{C.PROCESSED}/products.csv")
    N = len(prod)
    

    p2c = dict(zip(prod["new_product_id"].astype(int), prod[C.CATEGORY_COL].astype(int)))
    c2p = defaultdict(list)
    for p, c in p2c.items(): c2p[c].append(p)


    texts = get_text(prod)
    pid2tok = {p: set(t.lower().split()) for p, t in zip(prod["new_product_id"].astype(int), texts)}

    def jac(a, b):
        A_, B_ = pid2tok.get(a, set()), pid2tok.get(b, set())
        u = len(A_ | B_); return 0.0 if u == 0 else len(A_ & B_) / u

    np.random.seed(C.SEEDS[0])
    
    # Initialize positive pools
    pos1 = [None] * N
    pos2 = [None] * N
    pos3 = [None] * N
    

    M = np.load(f"{C.CACHE}/interaction_matrix.npy").astype(np.float32)
    norms = np.linalg.norm(M, axis=1, keepdims=True)
    norms[norms == 0] = 1e-9
    Mn = M / norms

    print("Constructing Item Contrastive Positives (pos1, pos2, pos3)...")
    for i in range(N):
        if i % 20000 == 0: print(f"  {i}/{N}")
        same = [x for x in c2p[p2c[i]] if x != i]
        
        if not same:
            pos1[i], pos2[i], pos3[i] = [], [], []
            continue
            

        if len(same) >= C.N_POS:
            pos1[i] = list(np.random.choice(same, C.N_POS, replace=False))
        else:
            pos1[i] = same
            

        sims = [(p, jac(i, p)) for p in same]
        sims = [(p, s) for p, s in sims if s > 0]
        sims.sort(key=lambda x: -x[1])
        pos2[i] = [p for p, _ in sims[:C.N_POS]]
        

        cand_vecs = Mn[same]
        anchor = Mn[i]
        v_sims = cand_vecs @ anchor
        k = min(C.N_POS, len(v_sims))
        top_idx = np.argpartition(-v_sims, k-1)[:k] if k > 0 else []
        pos3[i] = [same[j] for j in top_idx]

    print("Constructing Comp Contrastive Positives (pos_comp)...")
    data = np.load(f"{C.CACHE}/final_p.npz")
    ky, kx, p = data["keys_y"], data["keys_x"], data["final_p"]
    
    y2x = defaultdict(list)
    for y, x, prob in zip(ky.tolist(), kx.tolist(), p.tolist()):
        y2x[y].append((x, prob))
        
    pos_comp = [None] * N
    for y in tqdm(y2x.keys(), desc="Select Top Pos"):
        cands = sorted(y2x[y], key=lambda t: -t[1])
        pos_comp[y] = [x for x, _ in cands[:C.N_POS]]


    with open(f"{C.CACHE}/pos1.pkl", "wb") as f: pickle.dump(pos1, f)
    with open(f"{C.CACHE}/pos2.pkl", "wb") as f: pickle.dump(pos2, f)
    with open(f"{C.CACHE}/pos3.pkl", "wb") as f: pickle.dump(pos3, f)
    with open(f"{C.CACHE}/pos_comp.pkl", "wb") as f: pickle.dump(pos_comp, f)
    print("All contrastive positives constructed.")

if __name__ == "__main__":
    select_pos_samples()