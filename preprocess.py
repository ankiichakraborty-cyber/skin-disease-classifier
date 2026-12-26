"""Image clean-up shared by training and prediction."""
import cv2
import numpy as np

SIZE = 64


def remove_hair(image):
    """Find thin dark strands with a black-hat filter and paint over them."""
    grey = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    width = max(3, min(image.shape[:2]) // 12) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (width, width))
    strands = cv2.morphologyEx(grey, cv2.MORPH_BLACKHAT, kernel)
    _, mask = cv2.threshold(strands, 25, 255, cv2.THRESH_BINARY)
    # A large mask means a dark lesion was picked up, not hair, so leave it alone.
    if mask.mean() / 255 > 0.15:
        return image
    return cv2.inpaint(image, mask, 3, cv2.INPAINT_TELEA)


def centre_square(image):
    height, width = image.shape[:2]
    side = min(height, width)
    top, left = (height - side) // 2, (width - side) // 2
    return image[top:top + side, left:left + side]


def preprocess(image):
    """Turn an RGB uint8 image of any size into a clean SIZE x SIZE one."""
    image = np.ascontiguousarray(centre_square(image))
    image = cv2.resize(image, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    return remove_hair(image)
