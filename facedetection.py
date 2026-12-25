"""Face detection with OpenCV's bundled Haar cascade."""
import cv2

detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")


def face_detection(image_path):
    """Return (cropped grayscale faces, their boxes), or (None, None) if there are none."""
    image = cv2.imread(image_path)
    if image is None:
        return None, None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    boxes = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5)
    if len(boxes) == 0:
        return None, None
    return [gray[y:y + h, x:x + w] for (x, y, w, h) in boxes], [tuple(map(int, b)) for b in boxes]
