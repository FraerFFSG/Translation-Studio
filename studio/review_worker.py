"""DeepSeek reads the translation in its own process: «Остановить» ends the request at once. The key never appears in arguments or logs."""
import argparse
import sys

from . import pipeline as p, review
from .worker_runner import log


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('folder')
    parser.add_argument('--title', default='')
    parser.add_argument('--keys', default='')
    parser.add_argument('--fresh', action='store_true')
    args = parser.parse_args()
    key = review.load_key()
    if not key:
        raise review.ReviewError('Нет ключа DeepSeek. Введите его в разделе «Проверка перевода».')
    review.check(p.Manifest(args.folder), args.title, {k for k in args.keys.split(',') if k}, key, log, fresh=args.fresh)


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
        sys.exit(1)
