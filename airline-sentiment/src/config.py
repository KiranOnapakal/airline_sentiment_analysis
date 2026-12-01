"""
config.py
---------
Central configuration for the Airline Customer Sentiment project.

Every script imports paths, random seeds and label definitions from here so
that the whole analysis can be reproduced by changing values in ONE place.
"""
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths (all relative to the project root, so the project can live anywhere)
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_CSV = DATA_DIR / "Tweets.csv"                 # Kaggle "Twitter US Airline Sentiment"
SPLIT_DIR = DATA_DIR / "splits"                   # train / val / test CSVs written here
EMB_DIR = DATA_DIR / "embeddings"                 # GloVe file is cached here

RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
TABLE_DIR = RESULTS_DIR / "tables"
MODEL_DIR = RESULTS_DIR / "models"

for _d in (SPLIT_DIR, EMB_DIR, FIG_DIR, TABLE_DIR, MODEL_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------------------- #
# Pre-trained word embeddings (GloVe, 100-d, trained on 2B tweets)
# Pennington, Socher & Manning (2014). Mirrored by the gensim-data project.
# --------------------------------------------------------------------------- #
GLOVE_URL = ("https://github.com/RaRe-Technologies/gensim-data/releases/"
             "download/glove-twitter-100/glove-twitter-100.gz")
GLOVE_PATH = EMB_DIR / "glove-twitter-100.gz"
EMB_DIM = 100

# --------------------------------------------------------------------------- #
# Labels
# --------------------------------------------------------------------------- #
LABELS = ["negative", "neutral", "positive"]
LABEL2ID = {l: i for i, l in enumerate(LABELS)}
ID2LABEL = {i: l for l, i in LABEL2ID.items()}

# --------------------------------------------------------------------------- #
# Experimental protocol
# --------------------------------------------------------------------------- #
SEED = 42                 # global random seed
TEST_SIZE = 0.15          # 15 % held-out test set (touched only once, at the end)
VAL_SIZE = 0.15           # 15 % validation set (early stopping for neural nets)
CV_FOLDS = 5              # k-fold CV for classical-model hyper-parameter search
N_BOOTSTRAP = 1000        # bootstrap resamples for 95 % confidence intervals
N_JOBS = 2                # CPU workers for GridSearchCV (raise on bigger machines)

# --------------------------------------------------------------------------- #
# Plot style shared by all figures
# Sentiment is a polarity -> diverging scheme: warm orange / neutral gray / cool
# blue (safe for red-green colour-blindness). Models use a fixed categorical
# order so a model keeps the same colour in every figure.
# --------------------------------------------------------------------------- #
PALETTE = {"negative": "#f47230", "neutral": "#9e9e9e", "positive": "#257de0"}
CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac",
               "#008a17", "#6a4ce2", "#ec4647"]
SEQ_CMAP = "Blues"
INK, INK2 = "#191919", "#666666"


def set_plot_style():
    """Recessive axes & grid, readable type - applied before every figure."""
    import matplotlib as mpl
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.edgecolor": "#cccccc", "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8,
        "axes.axisbelow": True, "legend.frameon": False,
    })
