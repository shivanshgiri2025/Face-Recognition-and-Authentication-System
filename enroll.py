"""Enroll one consenting participant from photos or a webcam."""
import argparse
from pathlib import Path
import re
import cv2
import numpy as np
from face_utils import detect_face, descriptor

ROOT = Path(__file__).resolve().parent / 'data'


def identity_path(name):
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,40}', name):
        raise ValueError('Use 1–40 letters, digits, underscores or hyphens for the ID.')
    return ROOT / f'{name}.npz'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('identity')
    p.add_argument('--images', nargs='+', help='Consented image files; omit for webcam')
    p.add_argument('--samples', type=int, default=12)
    p.add_argument('--consent', action='store_true', required=True)
    args = p.parse_args()
    target = identity_path(args.identity)
    if target.exists():
        p.error('ID already exists. Delete its local template before re-enrolling.')
    features = []
    if args.images:
        for path in args.images:
            frame = cv2.imread(path)
            face, _ = detect_face(frame) if frame is not None else (None, None)
            if face is not None:
                features.append(descriptor(face))
            else:
                print(f'Skipped {path}: exactly one detectable face is required.')
    else:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            raise RuntimeError('Cannot open webcam. Try --images instead.')
        try:
            while len(features) < args.samples:
                ok, frame = cap.read()
                if not ok:
                    break
                face, box = detect_face(frame)
                if box:
                    x,y,w,h = box
                    cv2.rectangle(frame,(x,y),(x+w,y+h),(0,255,0),2)
                cv2.putText(frame, f'SPACE: capture {len(features)}/{args.samples}; Q: quit', (10,25), cv2.FONT_HERSHEY_SIMPLEX, .55,(0,255,0),1)
                cv2.imshow('Enroll',frame)
                key = cv2.waitKey(1) & 255
                if key == ord('q'):
                    break
                if key == 32 and face is not None:
                    features.append(descriptor(face))
        finally:
            cap.release()
            cv2.destroyAllWindows()
    if len(features) < 3:
        raise SystemExit('At least three usable samples are needed. No template saved.')
    ROOT.mkdir(exist_ok=True)
    np.savez_compressed(target, features=np.stack(features))
    print(f'Saved {len(features)} biometric templates locally for {args.identity}.')

if __name__ == '__main__':
    main()
