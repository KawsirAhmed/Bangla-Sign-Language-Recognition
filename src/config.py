"""Central configuration for the Bangla Sign Language (BdSL) Recognition system."""

from pathlib import Path

# Project directory layout
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
SNAPSHOTS_DIR = RESULTS_DIR / "snapshots"

DATASET_CSV = DATA_DIR / "bdsl_landmarks.csv"
LABELS_JSON = MODELS_DIR / "labels.json"
MODEL_PATH = MODELS_DIR / "bdsl_model.pkl"
METRICS_PATH = MODELS_DIR / "metrics.json"
HAND_LANDMARKER_TASK = MODELS_DIR / "hand_landmarker.task"

# Preferred macOS Bangla fonts (used by Pillow for crisp Unicode rendering)
BANGLA_FONT_CANDIDATES = [
    "/System/Library/Fonts/KohinoorBangla.ttc",
    "/System/Library/Fonts/Supplemental/Bangla MN.ttc",
    "/System/Library/Fonts/Supplemental/Bangla Sangam MN.ttc",
    "/Library/Fonts/KohinoorBangla.ttc",
]

# 12 Distinct Bangla Sign Language (BdSL) classes (Numerals 0-9 + 2 common signs)
BDSL_CLASSES = [
    {
        "id": 0,
        "key": "0_shunno",
        "bangla": "০ (শূন্য)",
        "token": "০",
        "english": "Zero",
        "guide": "Thumb + Index tip touch ('O' circle), other 3 fingers up",
    },
    {
        "id": 1,
        "key": "1_ek",
        "bangla": "১ (এক)",
        "token": "১",
        "english": "One",
        "guide": "Only Index finger straight up, others curled",
    },
    {
        "id": 2,
        "key": "2_dui",
        "bangla": "২ (দুই)",
        "token": "২",
        "english": "Two",
        "guide": "Index + Middle fingers up ('V' shape)",
    },
    {
        "id": 3,
        "key": "3_tin",
        "bangla": "৩ (তিন)",
        "token": "৩",
        "english": "Three",
        "guide": "Index + Middle + Ring fingers up, Thumb & Pinky curled",
    },
    {
        "id": 4,
        "key": "4_char",
        "bangla": "৪ (চার)",
        "token": "৪",
        "english": "Four",
        "guide": "Four fingers up, Thumb folded across palm",
    },
    {
        "id": 5,
        "key": "5_pach",
        "bangla": "৫ (পাঁচ)",
        "token": "৫",
        "english": "Five",
        "guide": "Open palm: all 5 fingers extended & spread",
    },
    {
        "id": 6,
        "key": "6_chhoy",
        "bangla": "৬ (ছয়)",
        "token": "৬",
        "english": "Six",
        "guide": "Thumb + Pinky extended (Shaka gesture)",
    },
    {
        "id": 7,
        "key": "7_sat",
        "bangla": "৭ (সাত)",
        "token": "৭",
        "english": "Seven",
        "guide": "Thumb + Index extended ('L' shape), others curled",
    },
    {
        "id": 8,
        "key": "8_aat",
        "bangla": "৮ (আট)",
        "token": "৮",
        "english": "Eight",
        "guide": "Thumb + Index + Middle extended, Ring & Pinky curled",
    },
    {
        "id": 9,
        "key": "9_noy",
        "bangla": "৯ (নয়)",
        "token": "৯",
        "english": "Nine",
        "guide": "Thumb + Index + Pinky extended, Middle & Ring curled",
    },
    {
        "id": 10,
        "key": "10_valo",
        "bangla": "ভালো (Good)",
        "token": "ভালো",
        "english": "Good",
        "guide": "Thumbs Up: only Thumb extended upward, 4 fingers curled",
    },
    {
        "id": 11,
        "key": "11_na",
        "bangla": "না / বন্ধ (No)",
        "token": "না",
        "english": "No / Stop",
        "guide": "Closed Fist: all fingers curled into palm",
    },
    {
        "id": 12,
        "key": "12_kharap",
        "bangla": "খারাপ (Bad)",
        "token": "খারাপ",
        "english": "Bad",
        "guide": "Thumbs Down: Thumb pointing downward, 4 fingers curled",
    },
    {
        "id": 13,
        "key": "13_olpo",
        "bangla": "অল্প (Little)",
        "token": "অল্প",
        "english": "Little",
        "guide": "Only Pinky finger up, all other fingers & thumb curled",
    },
    {
        "id": 14,
        "key": "14_sahajjo",
        "bangla": "সাহায্য (Help)",
        "token": "সাহায্য",
        "english": "Help",
        "guide": "Index + Pinky fingers up, Thumb folded, Middle & Ring curled",
    },
        # ==================== ENGLISH ALPHABET A-Z (26) ====================
    {"id": 15, "key": "15_a", "bangla": "A (এ)", "token": "A", "english": "A", "guide": "Closed fist, thumb alongside index (ASL 'A')"},
    {"id": 16, "key": "16_b", "bangla": "B (বি)", "token": "B", "english": "B", "guide": "3 fingers straight up, pinky half-curled, thumb across (modified ASL B)"},
    {"id": 17, "key": "17_c", "bangla": "C (সি)", "token": "C", "english": "C", "guide": "Curved hand like holding cup ('C' shape)"},
    {"id": 18, "key": "18_d", "bangla": "D (ডি)", "token": "D", "english": "D", "guide": "Index straight up, others curled, pinky half (modified ASL D)"},
    {"id": 19, "key": "19_e", "bangla": "E (ই)", "token": "E", "english": "E", "guide": "All fingers half-curled, thumb folded"},
    {"id": 20, "key": "20_f", "bangla": "F (এফ)", "token": "F", "english": "F", "guide": "OK sign: thumb + index touch, pinky half (modified ASL F)"},
    {"id": 21, "key": "21_g", "bangla": "G (জি)", "token": "G", "english": "G", "guide": "Thumb + index point sideways, pinky half (modified ASL G)"},
    {"id": 22, "key": "22_h", "bangla": "H (এইচ)", "token": "H", "english": "H", "guide": "Index + middle together, pinky half (modified ASL H)"},
    {"id": 23, "key": "23_i", "bangla": "I (আই)", "token": "I", "english": "I", "guide": "Pinky up, index half-bent (modified ASL I)"},
    {"id": 24, "key": "24_j", "bangla": "J (জে)", "token": "J", "english": "J", "guide": "Pinky up, index + middle half-bent (static approx J)"},
    {"id": 25, "key": "25_k", "bangla": "K (কে)", "token": "K", "english": "K", "guide": "Thumb + index + middle up, pinky half (modified ASL K)"},
    {"id": 26, "key": "26_l", "bangla": "L (এল)", "token": "L", "english": "L", "guide": "Thumb + index up, ring half-curled (modified ASL L)"},
    {"id": 27, "key": "27_m", "bangla": "M (এম)", "token": "M", "english": "M", "guide": "3 fingers half-curled over thumb (modified ASL M)"},
    {"id": 28, "key": "28_n", "bangla": "N (এন)", "token": "N", "english": "N", "guide": "2 fingers half-curled over thumb (modified ASL N)"},
    {"id": 29, "key": "29_o", "bangla": "O (ও)", "token": "O", "english": "O", "guide": "Thumb + all fingers half-curled, pinky curled (modified ASL O)"},
    {"id": 30, "key": "30_p", "bangla": "P (পি)", "token": "P", "english": "P", "guide": "Thumb + index up, middle half (modified ASL P)"},
    {"id": 31, "key": "31_q", "bangla": "Q (কিউ)", "token": "Q", "english": "Q", "guide": "Thumb + index + middle half-curled (modified ASL Q)"},
    {"id": 32, "key": "32_r", "bangla": "R (আর)", "token": "R", "english": "R", "guide": "Index straight, middle half, ring curled, pinky half (modified ASL R)"},
    {"id": 33, "key": "33_s", "bangla": "S (এস)", "token": "S", "english": "S", "guide": "Fist with index + pinky half-curled (modified ASL S)"},
    {"id": 34, "key": "34_t", "bangla": "T (টি)", "token": "T", "english": "T", "guide": "Thumb + index + middle half, ring curled, pinky half (modified ASL T)"},
    {"id": 35, "key": "35_u", "bangla": "U (ইউ)", "token": "U", "english": "U", "guide": "Index + middle up, ring half (modified ASL U)"},
    {"id": 36, "key": "36_v", "bangla": "V (ভি)", "token": "V", "english": "V", "guide": "Index + middle up, ring + pinky half-curled (modified ASL V)"},
    {"id": 37, "key": "37_w", "bangla": "W (ডব্লিউ)", "token": "W", "english": "W", "guide": "Thumb extended + 3 fingers up, pinky curled (modified ASL W)"},
    {"id": 38, "key": "38_x", "bangla": "X (এক্স)", "token": "X", "english": "X", "guide": "Index half-curled (hooked), others curled (modified ASL X)"},
    {"id": 39, "key": "39_y", "bangla": "Y (ওয়াই)", "token": "Y", "english": "Y", "guide": "Thumb + pinky up, index half-bent (modified ASL Y)"},
    {"id": 40, "key": "40_z", "bangla": "Z (জেড)", "token": "Z", "english": "Z", "guide": "Thumb + index half + pinky half (static approx Z)"},

]


CLASS_BY_KEY = {item["key"]: item for item in BDSL_CLASSES}

SPOKEN_BANGLA_MAP = {
    "০": "শূন্য",
    "১": "এক",
    "২": "দুই",
    "৩": "তিন",
    "৪": "চার",
    "৫": "পাঁচ",
    "৬": "ছয়",
    "৭": "সাত",
    "৮": "আট",
    "৯": "নয়",
    "ভালো": "ভালো",
    "না": "না",
    "খারাপ": "খারাপ",
    "অল্প": "অল্প",
    "সাহায্য": "সাহায্য",
        # English alphabet Bangla pronunciation (Piya voice-e)
    "A": "এ", "B": "বি", "C": "সি", "D": "ডি", "E": "ই", "F": "এফ",
    "G": "জি", "H": "এইচ", "I": "আই", "J": "জে", "K": "কে", "L": "এল",
    "M": "এম", "N": "এন", "O": "ও", "P": "পি", "Q": "কিউ", "R": "আর",
    "S": "এস", "T": "টি", "U": "ইউ", "V": "ভি", "W": "ডব্লিউ", "X": "এক্স",
    "Y": "ওয়াই", "Z": "জেড",
}

# Real-time inference parameters
CONFIDENCE_THRESHOLD = 0.55
SMOOTHING_WINDOW = 10
HOLD_FRAMES_TO_COMMIT = 18
