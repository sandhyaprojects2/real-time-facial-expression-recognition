
import cv2
import numpy as np
import time

from src.predict import predict, predict_ensemble
from src.model import CLASSES


# Configuration
SMOOTHING_ALPHA = 0.20
FACE_SMOOTHING_ALPHA = 0.40
CONFIDENCE_THRESHOLD = 0.45
MARGIN_THRESHOLD = 0.10

smoothed_scores = None
smoothed_box = None
last_update = None


def smooth_predictions(scores):

    global smoothed_scores, last_update

    now = time.monotonic()

    if smoothed_scores is None:

        smoothed_scores = scores.copy()

    else:

        elapsed = now - last_update

        alpha = 1 - (1 - SMOOTHING_ALPHA) ** (
            elapsed * 15
        )

        for label in CLASSES:

            smoothed_scores[label] = (
                alpha * scores[label]
                + (1 - alpha) * smoothed_scores[label]
            )

    last_update = now

    return smoothed_scores.copy()


def smooth_face_box(box):

    global smoothed_box

    box = np.array(box, dtype=float)

    if smoothed_box is None:

        smoothed_box = box

    else:

        smoothed_box = (
            FACE_SMOOTHING_ALPHA * box
            + (1 - FACE_SMOOTHING_ALPHA) * smoothed_box
        )

    return smoothed_box.astype(int)


def reset_predictions():

    global smoothed_scores, smoothed_box, last_update

    smoothed_scores = None
    smoothed_box = None
    last_update = None


def get_expression(scores):

    ranked = sorted(
        scores.items(),
        key=lambda item: -item[1]
    )

    best_label, best_score = ranked[0]
    second_score = ranked[1][1]

    if (
        best_score < CONFIDENCE_THRESHOLD
        or best_score - second_score < MARGIN_THRESHOLD
    ):

        return 'Uncertain', best_score

    return best_label.capitalize(), best_score


def analyze(frame, model, detector, show_quit_hint=True):

    gray = cv2.cvtColor(
        frame, cv2.COLOR_BGR2GRAY
    )

    faces = detector.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40)
    )

    scores = None
    expression = 'No face detected'
    confidence = 0

    height, width = frame.shape[:2]

    if len(faces):

        box = max(
            faces,
            key=lambda f: f[2] * f[3]
        )

        x, y, w, h = smooth_face_box(box)

        x1 = max(0, x)
        y1 = max(0, y)
        x2 = min(width, x + w)
        y2 = min(height, y + h)

        face = gray[y1:y2, x1:x2]

        if face.size > 0:

            if isinstance(model, dict):

                raw_scores = predict_ensemble(
                    model, face
                )

            else:

                raw_scores = predict(
                    model, face
                )

            scores = smooth_predictions(raw_scores)

            expression, confidence = get_expression(
                scores
            )

            color = (
                (0, 200, 255)
                if expression == 'Uncertain'
                else (80, 220, 100)
            )

            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            label = (
                'Uncertain'
                if expression == 'Uncertain'
                else f'{expression}: {confidence:.0%}'
            )

            cv2.putText(
                frame,
                label,
                (x1, max(25, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                color,
                2
            )

        else:

            reset_predictions()

    else:

        reset_predictions()

    # Create the side panel
    panel = np.full(
        (height, 340, 3),
        25,
        dtype=np.uint8
    )

    cv2.putText(
        panel,
        'EXPRESSION DETECTOR',
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        1
    )

    cv2.putText(
        panel,
        'Visible expression scores',
        (15, 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (170, 170, 170),
        1
    )

    cv2.putText(
        panel,
        'Current expression',
        (15, 85),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (180, 180, 180),
        1
    )

    cv2.putText(
        panel,
        expression,
        (15, 115),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        (80, 220, 100)
        if expression not in [
            'Uncertain', 'No face detected'
        ]
        else (0, 200, 255),
        2
    )

    spacing = max(
        24,
        min(65, (height - 170) // 7)
    )

    # Keep expression positions fixed
    for i, label in enumerate(CLASSES):

        score = scores[label] if scores else 0

        y = 150 + i * spacing

        is_best = (
            scores is not None
            and label == max(scores, key=scores.get)
            and expression != 'Uncertain'
        )

        color = (
            (80, 220, 100)
            if is_best
            else (200, 160, 90)
        )

        cv2.putText(
            panel,
            f'{label.capitalize()}: {score:.1%}',
            (15, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1
        )

        cv2.rectangle(
            panel,
            (15, y + 7),
            (320, y + 17),
            (60, 60, 60),
            -1
        )

        if score > 0:

            cv2.rectangle(
                panel,
                (15, y + 7),
                (15 + int(score * 305), y + 17),
                color,
                -1
            )

    if show_quit_hint:
        cv2.putText(
            panel,
            'Press Q to quit',
            (15, height - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (150, 150, 150),
            1
        )

    return np.hstack([frame, panel]), scores


def make_detector():

    return cv2.CascadeClassifier(
        cv2.data.haarcascades
        + 'haarcascade_frontalface_default.xml'
    )