"""Local rotating action journal; media stays in the project, never in the log."""
import json
import logging
import threading
from contextvars import ContextVar
from logging.handlers import RotatingFileHandler
from .ffmpeg_tools import WGP_ROOT

LOG_PATH = WGP_ROOT / 'outputs' / 'scene_studio' / 'logs' / 'actions.jsonl'
_lock = threading.Lock()
_logger = None
CALL_ID = ContextVar('scene_studio_call_id', default='')


def record(action, phase, **details):
    global _logger
    try:
        with _lock:
            if _logger is None:
                LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
                _logger = logging.getLogger('scene_studio.actions')
                _logger.setLevel(logging.INFO)
                _logger.propagate = False
                handler = RotatingFileHandler(LOG_PATH, maxBytes=4*1024*1024, backupCount=3, encoding='utf-8')
                handler.setFormatter(logging.Formatter('%(message)s'))
                _logger.addHandler(handler)
        from datetime import datetime
        details.setdefault('call_id', CALL_ID.get())
        _logger.info(json.dumps(dict(time=datetime.now().astimezone().isoformat(), action=action,
                                    phase=phase, **details), ensure_ascii=False, default=str))
    except Exception:
        logging.getLogger(__name__).exception('Cannot write Translation Studio journal')
