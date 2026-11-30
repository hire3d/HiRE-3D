#!/usr/bin/env python3
"""Build one deterministic ScanQA answer vocabulary for every model branch."""

import argparse
import collections
import hashlib
import json
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--qa-file',
        action='append',
        required=True,
        help='ScanQA JSON file. Repeat to combine multiple splits.')
    parser.add_argument('--output', required=True)
    parser.add_argument(
        '--order',
        choices=('bridge', 'alphabetical'),
        default='bridge',
        help='BridgeQA uses descending frequency, then lexical order.')
    parser.add_argument('--min-frequency', type=int, default=1)
    parser.add_argument('--max-size', type=int, default=-1)
    parser.add_argument('--expected-size', type=int)
    return parser.parse_args()


def main():
    args = parse_args()
    answer_counter = collections.Counter()
    for filename in args.qa_file:
        with Path(filename).open('r', encoding='utf-8') as file:
            records = json.load(file)
        for record in records:
            answer_counter.update(record['answers'])

    items = [
        (answer, frequency)
        for answer, frequency in answer_counter.items()
        if frequency >= args.min_frequency
    ]
    if args.order == 'bridge':
        items.sort(key=lambda item: (-item[1], item[0]))
    else:
        items.sort(key=lambda item: item[0])
    if args.max_size >= 0:
        items = items[:args.max_size]
    answers = [answer for answer, _ in items]

    if args.expected_size is not None and len(answers) != args.expected_size:
        raise RuntimeError(
            f'Expected {args.expected_size} answers, got {len(answers)}.')

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        answers, ensure_ascii=False, indent=2).encode('utf-8')
    output.write_bytes(payload + b'\n')
    digest = hashlib.sha256(payload).hexdigest()
    print(f'Wrote {len(answers)} answers to {output}')
    print(f'SHA256: {digest}')


if __name__ == '__main__':
    main()
