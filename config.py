"""Central configuration: paths, label maps, and hyperparameters."""
import os
from dataclasses import dataclass

# Project dir holds the code + generated artifacts; data root is env-overridable for the VM.
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_ROOT = os.environ.get("MER_DATA_ROOT", "/Users/ifihan/Desktop/mer-project")

# 3-class scheme (matches CausalNet combined CSV: 0=negative, 1=positive, 2=surprise).
CLASS_NAMES = ["negative", "positive", "surprise"]
CLASS_TO_IDX = {"negative": 0, "positive": 1, "surprise": 2}

# MEGC composite emotion -> 3-class mapping. Emotions absent here are excluded.
CASME2_EMOTION_MAP = {
    "happiness": "positive",
    "disgust": "negative",
    "repression": "negative",
    "surprise": "surprise",
}
SAMM_EMOTION_MAP = {
    "happiness": "positive",
    "anger": "negative",
    "contempt": "negative",
    "disgust": "negative",
    "fear": "negative",
    "sadness": "negative",
    "surprise": "surprise",
}


@dataclass
class Config:
    data_root: str = DATA_ROOT

    # CASME II paths and naming.
    casme2_frames: str = f"{DATA_ROOT}/CASME_II/CASME2_RAW_selected"
    casme2_coding: str = f"{DATA_ROOT}/CASME_II/CASME2-coding-20140508.xlsx"

    # SAMM paths and naming.
    samm_frames: str = f"{DATA_ROOT}/SAMM_Dataset/SAMM"
    samm_coding: str = f"{DATA_ROOT}/SAMM_Dataset/SAMM_Micro_FACS_Codes_v2.xlsx"

    # Landmark model (present on VM and locally).
    landmark_model: str = os.environ.get(
        "MER_LANDMARK_MODEL", f"{PROJECT_ROOT}/shape_predictor_68_face_landmarks.dat")

    # Preprocessing.
    align_size: int = 128        # aligned grayscale face resolution
    flow_size: int = 28          # network input resolution (HTNet recipe)
    cache_dir: str = f"{PROJECT_ROOT}/cache"

    # Training.
    seed: int = 0
    n_seeds: int = 5             # final reported runs; dev can use 1
    max_epochs: int = 800
    patience: int = 50
    min_delta: float = 1e-4
    overfit_window: int = 15
    early_stopping: bool = True
    lr: float = 5e-5
    batch_size: int = 32
    n_val_subjects: int = 4      # nested subject-independent validation hold-out
    select_on: str = "val"       # "test" = CausalNet's rule: no val set, epoch chosen on the test subject

    results_dir: str = f"{PROJECT_ROOT}/results"
    ckpt_dir: str = f"{PROJECT_ROOT}/checkpoints"


CFG = Config()
