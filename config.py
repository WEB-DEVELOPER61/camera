"""
Central configuration for the hand-sign controller.

All tunable numbers live here. Distances/velocities marked "height units" are
measured in fractions of the camera frame HEIGHT (x is scaled by aspect ratio so
horizontal and vertical distances are comparable).
"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
CALIBRATION_FILE = BASE_DIR / "desk_calibration.json"

# ----------------------------------------------------------------------------
# MediaPipe model files (downloaded automatically on first run)
# ----------------------------------------------------------------------------
HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
GESTURE_RECOGNIZER_URL = (
    "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/"
    "gesture_recognizer/float16/1/gesture_recognizer.task"
)
HAND_LANDMARKER_PATH = MODEL_DIR / "hand_landmarker.task"
GESTURE_RECOGNIZER_PATH = MODEL_DIR / "gesture_recognizer.task"

MIN_DETECT_CONF = 0.6
MIN_PRESENCE_CONF = 0.6
MIN_TRACK_CONF = 0.5

# ----------------------------------------------------------------------------
# Cameras  (run camera_test.py to confirm which index is which)
# ----------------------------------------------------------------------------
LAPTOP_CAM_INDEX = 0
DESK_CAM_INDEX = 1
LAPTOP_CAM_RES = (640, 480)
DESK_CAM_RES = (1280, 720)
CAM_BACKEND = "DSHOW"        # "DSHOW" (lowest latency on Windows), "MSMF" or "ANY"
USE_MJPG = True              # MJPG gives 30 FPS on most USB webcams
FLIP_LAPTOP_CAM = True       # mirror view so "swipe right" feels natural
FLIP_DESK_CAM = False

SLEEP_FPS = 12               # camera 0 polling rate while sleeping
PC_FPS = 30                  # camera 0 rate in PC CONTROL
DESK_FPS = 30                # camera 1 rate in DESK KEYBOARD
DESK_CAM0_FPS = 8            # camera 0 rate IF desk-mode exit via camera 0 is on

# ----------------------------------------------------------------------------
# State names (shown in the HUD pill)
# ----------------------------------------------------------------------------
STATE_SLEEP = "SLEEP"
STATE_PC = "PC CONTROL"
STATE_DESK = "DESK KEYBOARD"

# ----------------------------------------------------------------------------
# Hand-pose geometry
# ----------------------------------------------------------------------------
FINGER_EXT_RATIO = 1.15      # tip-to-wrist / pip-to-wrist ratio => finger extended
THUMB_EXT_RATIO = 0.75       # thumb-tip to index-MCP, in palm sizes => thumb extended
THUMB_DOWN_MARGIN = 0.6      # thumb tip must be this many palm sizes below its MCP
PINCH_ON = 0.28              # thumb-index tip distance / palm size => pinch starts
PINCH_OFF = 0.45             # ...and pinch ends above this (hysteresis)

# ----------------------------------------------------------------------------
# State transitions / hold gestures
# ----------------------------------------------------------------------------
# pose name -> seconds to hold still. Poses: open, two (peace/victory).
WAKE_SIGNS = {"open": 1.5, "two": 1.2}
WAKE_STILL_RADIUS = 0.10     # wrist may drift this much (height units) during a hold

TOGGLE_POSES = ("shaka", "three")   # keyboard-mode toggle: Shaka OR 3 fingers up
TOGGLE_HOLD_S = 1.0
TOGGLE_STILL_RADIUS = 0.15
SLEEP_HOLD_S = 1.5           # Thumbs Down
FIST_HOLD_S = 0.5            # Closed fist -> space
HOLD_GRACE_S = 0.2           # pose may flicker this long without resetting a hold
COOLDOWN_S = 0.8             # minimum gap between repeated actions
POST_TRANSITION_IGNORE_S = 1.0

# ----------------------------------------------------------------------------
# PC CONTROL gestures
# ----------------------------------------------------------------------------
# Index finger pointing + quick vertical move (height units)
FLICK_WINDOW_S = 0.30
FLICK_MIN_DISP = 0.10
FLICK_MIN_SPEED = 0.70
FLICK_REARM_SPEED = 0.25     # must slow below this before another flick can arm
FLICK_UP_KEY = "down"        # flick UP   -> next Short/Reel
FLICK_DOWN_KEY = "up"        # flick DOWN -> previous Short/Reel

# Index+middle extended, ring+pinky curled, quick horizontal move
SWIPE_WINDOW_S = 0.35
SWIPE_MIN_DISP = 0.25
SWIPE_MIN_SPEED = 0.80
SWIPE_REARM_SPEED = 0.30
SWIPE_MODE = "tabs"          # "tabs": Ctrl+Tab / Ctrl+Shift+Tab ; "apps": Alt+Tab / Alt+Shift+Tab

# Pinch + vertical move => master volume
VOLUME_GAIN = 2.0            # full 0..1 volume sweep per 0.5 frame heights of hand travel
VOLUME_DEADZONE = 0.015
VOLUME_SMOOTH = 0.35         # EMA factor applied to the target volume each frame
PINCH_RELEASE_IGNORE_S = 0.6

# ----------------------------------------------------------------------------
# DESK KEYBOARD
# ----------------------------------------------------------------------------
DESK_WARP_SIZE = (960, 360)  # size of the top-down virtual keyboard image
TYPING_TIPS = (8, 12)        # landmark ids: 8 = index tip, 12 = middle tip
EMA_ALPHA = 0.55             # fingertip position smoothing (higher = less lag)
VEL_ALPHA = 0.60             # velocity smoothing

# Tap = downward velocity spike, followed by stop. Units: height units / second.
TAP_VEL_DOWN = 0.35
TAP_STOP_VEL = 0.12
TAP_STOP_FRAMES = 1          # consecutive "stopped" frames required to fire
TAP_WINDOW_S = 0.30          # spike must be followed by a stop within this time
TAP_MIN_TRAVEL = 0.012       # fingertip must drop at least this far (height units)
TAP_WRIST_COMP = 0.6         # subtract this share of wrist velocity (ignore whole-hand moves)
# Release lock: after a tap, finger must lift or slide before it can tap again
TAP_RELEASE_RISE = 0.010
TAP_RELEASE_MOVE = 0.05
TAP_MIN_LOCK_S = 0.08
CROSSTALK_S = 0.08           # other fingers on the same hand are muted after a tap
HAND_LOST_S = 0.4

# Landmark z-drop fallback (useful if camera looks straight down at the desk)
TAP_USE_Z = True
TAP_Z_SIGN = 1               # +1: z increasing (away from camera) counts as "down"; flip to -1 if needed
TAP_Z_VEL = 1.2
TAP_Z_STOP_VEL = 0.5

# Leaving DESK KEYBOARD
DESK_EXIT_HOLD_S = 1.5       # flat open palm on camera 1
DESK_EXIT_STILL_RADIUS = 0.05
DESK_EXIT_ALSO_TOGGLE = True # Shaka held on camera 1 also exits
DESK_EXIT_VIA_CAM0 = False   # True: keep camera 0 alive at DESK_CAM0_FPS and accept the toggle sign there
DESK_PREVIEW = False         # show the warped keyboard window (it can steal focus when it opens!)

# ----------------------------------------------------------------------------
# Virtual QWERTY layout: (x_offset_in_key_units, [(label, width_in_key_units), ...])
# ----------------------------------------------------------------------------
QWERTY_LAYOUT = [
    (0.0,  [(c, 1.0) for c in "1234567890"] + [("BKSP", 2.0)]),
    (0.5,  [(c, 1.0) for c in "QWERTYUIOP"]),
    (0.75, [(c, 1.0) for c in "ASDFGHJKL"] + [("ENTER", 2.0)]),
    (1.25, [(c, 1.0) for c in "ZXCVBNM"] + [(",", 1.0), (".", 1.0)]),
    (3.0,  [("SPACE", 6.0)]),
]
SPECIAL_KEYS = {"BKSP": "backspace", "ENTER": "enter", "SPACE": "space"}

# ----------------------------------------------------------------------------
# Misc
# ----------------------------------------------------------------------------
HUD_MARGIN_RIGHT = 16
HUD_MARGIN_TOP = 10
