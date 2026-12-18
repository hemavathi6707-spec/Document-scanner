import cv2
import numpy as np


def order_corners(points):
    """Return four points in top-left, top-right, bottom-right, bottom-left order."""
    points = np.asarray(points, dtype=np.float32).reshape(4, 2)
    sums = points.sum(axis=1)
    differences = np.diff(points, axis=1).reshape(4)
    return np.array(
        [
            points[np.argmin(sums)],
            points[np.argmin(differences)],
            points[np.argmax(sums)],
            points[np.argmax(differences)],
        ],
        dtype=np.float32,
    )


def detect_document_corners(image):
    """Find the largest clear four-sided page outline, or return None."""
    height, width = image.shape[:2]
    scale = min(1.0, 1200.0 / max(height, width))
    if scale < 1:
        working = cv2.resize(
            image, (int(width * scale), int(height * scale)), interpolation=cv2.INTER_AREA
        )
    else:
        working = image.copy()

    gray = cv2.cvtColor(working, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), dtype=np.uint8), iterations=1)

    image_area = working.shape[0] * working.shape[1]
    for source in (edges, cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        11,
        2,
    )):
        contours, _ = cv2.findContours(
            source, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE
        )
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:30]:
            perimeter = cv2.arcLength(contour, True)
            if perimeter == 0:
                continue
            polygon = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
            if (
                len(polygon) == 4
                and cv2.contourArea(polygon) >= 0.2 * image_area
                and cv2.isContourConvex(polygon)
            ):
                corners = order_corners(polygon.reshape(4, 2))
                return corners / scale
    return None


def scan_document(image, corners, mode="Grayscale", contrast=2.0):
    """Perspective-correct a page and improve its readability."""
    source = np.asarray(corners, dtype=np.float32).reshape(4, 2)
    top_left, top_right, bottom_right, bottom_left = source

    width = max(
        np.linalg.norm(bottom_right - bottom_left),
        np.linalg.norm(top_right - top_left),
    )
    height = max(
        np.linalg.norm(top_right - bottom_right),
        np.linalg.norm(top_left - bottom_left),
    )
    output_width, output_height = int(round(width)), int(round(height))
    if output_width < 2 or output_height < 2:
        raise ValueError("The selected corners do not form a usable page.")

    destination = np.array(
        [
            [0, 0],
            [output_width - 1, 0],
            [output_width - 1, output_height - 1],
            [0, output_height - 1],
        ],
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(source, destination)
    warped = cv2.warpPerspective(image, transform, (output_width, output_height))

    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    enhanced = cv2.createCLAHE(clipLimit=float(contrast), tileGridSize=(8, 8)).apply(gray)
    if mode == "Black and white":
        return cv2.adaptiveThreshold(
            enhanced,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            21,
            10,
        )
    return enhanced
