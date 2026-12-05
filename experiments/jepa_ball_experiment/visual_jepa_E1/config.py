from pathlib import Path
ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT.parent.parent.parent / 'datasets' / 'ball3d' / 'data' / 'ball3d_dataset_a'
DIAGNOSTICS_DIR = ROOT / 'results' / 'E1_4a'

SEEDS = [30]
SPLIT_SEED = 2000

TRAIN_FRAC = 0.8
TEST_FRAC = 0.1
VAL_FRAC = 0.1

IMAGE_SIZE = 128
POOL_SIZE = 8

CONTEXT_FRAMES = 8
FUTURE_FRAMES = 8
FRAME_STRIDE = 2
WINDOW_STEP = 8  # first frame index increment between samples; reduce for more windows

EMBED_DIM = 64
LATENT_DIM = 16

BATCH_SIZE = 64 #16
#EPOCHS = 30 #T
#PATIENCE = 15

#LR = 3e-5 #3e-4
#WEIGHT_DECAY = 1e-4
#EMA_MOMENTUM = 0.996
NUM_WORKERS = 2 #2

DEVICE = 'auto'
MAX_EPISODES = 200 #T # None  # e.g. 10 for smoke test, 2000 for full dataset
MIN_EPISODES = 10 # Minimal quantity of videos for training
MAX_WINDOWS_PER_EPISODE = 16 #None
#PROBE_RIDGE_ALPHA = 10.0

# Explicit Regularization
LAMBDA_PRED = 25.0
MU_VAR = 25.0
NU_COV = 1.0

GAMMA = 1.0
EPSILON = 1e-4

# Gradient Diagnostics
DIAGNOSTIC_BATCHES = 20

EPSILON_VALUES = [1e-4,
                  1e-6,
                  1e-8,
                  1e-10,
                  1e-12]

