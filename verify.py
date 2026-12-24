"""One-to-one verification against a claimed identity, not identity search."""
import argparse
import cv2
import numpy as np
from face_utils import detect_face, descriptor, distance
from enroll import identity_path


def verify(frame, templates, threshold):
    face, box = detect_face(frame)
    if face is None:
        return None, None, box
    distances = sorted(distance(descriptor(face), template) for template in templates)
    score = float(np.mean(distances[:min(3, len(distances))]))
    return score <= threshold, score, box


def main():
    p = argparse.ArgumentParser()
    p.add_argument('identity')
    p.add_argument('--image')
    p.add_argument('--threshold', type=float, default=.30, help='Illustrative threshold; calibrate on held-out samples')
    p.add_argument('--consent', action='store_true', required=True)
    args = p.parse_args()
    if not 0 <= args.threshold <= 1:
        p.error('Threshold must be between 0 and 1.')
    path = identity_path(args.identity)
    if not path.exists():
        p.error('Unknown claimed identity. Enroll first.')
    with np.load(path, allow_pickle=False) as data:
        templates = data['features']
    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            p.error('Cannot read image.')
    else:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            raise RuntimeError('Cannot open webcam.')
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError('Cannot read webcam.')
                cv2.imshow('SPACE: verify; Q: quit',frame)
                key = cv2.waitKey(1) & 255
                if key == ord('q'):
                    return
                if key == 32:
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()
    accepted, score, _ = verify(frame, templates, args.threshold)
    if accepted is None:
        print('Exactly one detectable face is required.')
    else:
        print(f'{"MATCH" if accepted else "NO MATCH"}; distance={score:.4f}; threshold={args.threshold:.4f}')

if __name__ == '__main__':
    main()
