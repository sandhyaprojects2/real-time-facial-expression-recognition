import argparse
import cv2
from src.camera import analyze, make_detector
from src.predict import load_ensemble

if __name__ == '__main__':

    parser = argparse.ArgumentParser(description="Live facial expression classification")
    parser.add_argument("--ensemble", choices=["two", "three"], default="three")
    args = parser.parse_args()

    print("Loading ensemble model...")

    model = load_ensemble(args.ensemble)
    detector = make_detector()

    print("Model loaded successfully!")
    print(f"Ensemble: {args.ensemble}")
    print("Opening camera...")
    print("Press Q to quit.")

    cap = cv2.VideoCapture(0)

    try:
        if not cap.isOpened():
            raise RuntimeError(
                'Cannot open camera. Check camera permissions.'
            )

        while True:
            ok, frame = cap.read()

            if not ok:
                break

            frame, _ = analyze(frame, model, detector)

            cv2.imshow('Facial Expression Detector', frame)

            if cv2.waitKey(1) & 0xff == ord('q'):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
