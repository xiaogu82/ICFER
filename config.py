import os

DATASET = "instacart"  # "instacart" or "hm"
BASE = "/root/autodl-tmp"

# ==================== Hyperparameters (Table 3) ====================
if DATASET == "instacart":
    RAW_DATA = f"{BASE}/datasets/instacart"
    INTERIM = f"{BASE}/instacart/interim"
    PROCESSED = f"{BASE}/instacart/processed"
    CACHE = f"{BASE}/instacart/cache"
    MODELS_DIR = f"{BASE}/instacart/models"

    BATCH_SIZE = 512
    N_NEG = 511       # in-batch negatives
    N_POS = 5
    K_SIM = 3
    GAMMA = 1.0
    D = 100
    ALPHA = 0.7
    TAU_SIG = 2.0
    TAU_CL = 0.1
    LAMBDA_ITEM = 0.3
    LAMBDA_COM = 0.5
    CATEGORY_COL = "aisle_id"

elif DATASET == "hm":
    RAW_DATA = f"{BASE}/datasets/hm"
    INTERIM = f"{BASE}/hm/interim"
    PROCESSED = f"{BASE}/hm/processed"
    CACHE = f"{BASE}/hm/cache"
    MODELS_DIR = f"{BASE}/hm/models"

    BATCH_SIZE = 64
    N_NEG = 63        # in-batch negatives
    N_POS = 15
    K_SIM = 20
    GAMMA = 1.0
    D = 256
    ALPHA = 0.7
    TAU_SIG = 2.0
    TAU_CL = 0.05
    LAMBDA_ITEM = 0.3
    LAMBDA_COM = 0.3
    CATEGORY_COL = "product_type_no"
else:
    raise ValueError("Unknown dataset")

for _p in [INTERIM, PROCESSED, CACHE, MODELS_DIR]:
    os.makedirs(_p, exist_ok=True)

# ==================== Experiment Settings ====================
SEEDS = [3, 4, 5, 6, 7]
EPOCHS = 10
LR = 0.001

# ==================== Other Defaults ====================
BERT_MODEL = "/root/autodl-tmp/code/distilbert-base-uncased"
BERT_MAX_LEN = 32
MIN_ORDERS = 3 if DATASET == "instacart" else 4
MAX_SEQ_LEN = 50
FF_DIM = 64
DROPOUT = 0.1
LAST_K = 5
TOP_K = 20
CHUNK_SIZE = 256