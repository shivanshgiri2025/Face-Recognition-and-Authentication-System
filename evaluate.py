"""Evaluate FAR/FRR on a CSV of held-out, consented images and claimed IDs."""
import argparse
import csv
import cv2
import numpy as np
from enroll import identity_path
from verify import verify


def main():
    p = argparse.ArgumentParser()
    p.add_argument('csv_file', help='CSV columns: image,identity,genuine (1 or 0)')
    p.add_argument('--threshold', type=float, default=.30)
    p.add_argument('--consent', action='store_true', required=True)
    args = p.parse_args()
    if not 0 <= args.threshold <= 1:
        p.error('Threshold must be between 0 and 1.')
    genuine = impostor = false_accept = false_reject = skipped = 0
    with open(args.csv_file, newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            frame = cv2.imread(row['image'])
            if frame is None:
                raise ValueError(f"Cannot read {row['image']}")
            with np.load(identity_path(row['identity']), allow_pickle=False) as data:
                accepted, _, _ = verify(frame, data['features'], args.threshold)
            if row['genuine'] not in ('0', '1'):
                raise ValueError('genuine must be 0 or 1')
            if accepted is None:
                skipped += 1
                accepted = False  # failure to acquire is treated as a rejection
            if row['genuine'] == '1':
                genuine += 1
                false_reject += not accepted
            else:
                impostor += 1
                false_accept += accepted
    print('Genuine trials:', genuine, 'Impostor trials:', impostor, 'Detection failures:', skipped)
    print('FAR:', f'{false_accept/impostor:.2%}' if impostor else 'N/A')
    print('FRR:', f'{false_reject/genuine:.2%}' if genuine else 'N/A')

if __name__ == '__main__':
    main()
