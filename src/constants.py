from pathlib import Path
ROOT_DIR = Path(__file__).parents[1]

IMAGE_RGB_PATH : Path = ROOT_DIR / 'data' / 'picture_RGB.jpg'

IMAGE_L_PATH : Path = ROOT_DIR / 'data' / 'picture_L.jpg'

IMAGE_RGB_HARD_PATH : Path = ROOT_DIR / 'data' / 'picture_RGB_hard.jpg'

IMAGE_L_HARD_PATH  : Path = ROOT_DIR / 'data' / 'picture_L_hard.jpg'

K_VALUE = 100

IMAGE_RGB_WITH_MASK_PATH : Path = ROOT_DIR / 'data' / "picture_RGB_with_mask_1.jpg"

BINARY_MASK : Path = ROOT_DIR / 'binary_mask' / 'mask_for_1.png'
IMAGE_RESULT_PATH = ROOT_DIR / 'results'

NUMBER_OF_ITERATION = 4

THRESHOLD_ENERGY = 0.85


