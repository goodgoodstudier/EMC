# -*- coding: utf-8 -*-
"""Logging utility with rank filtering and per-rank log files."""

import logging
import os
import sys
from datetime import datetime


class RankFilter(logging.Filter):
    """仅 rank 0 输出 INFO 及以上，其他 rank 只输出 WARNING。"""
    def __init__(self, rank=0):
        self.rank = rank

    def filter(self, record):
        if record.levelno >= logging.WARNING:
            return True
        return self.rank == 0


def setup_logger(name, rank=0, log_dir="logs", debug=False):
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG if debug else logging.INFO)
    logger.handlers.clear()
    os.makedirs(log_dir, exist_ok=True)

    console = logging.StreamHandler(sys.stdout)
    console.setLevel(logging.DEBUG if debug else logging.INFO)
    console.addFilter(RankFilter(rank))
    formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    console.setFormatter(formatter)
    logger.addHandler(console)

    log_file = os.path.join(
        log_dir, f"{name}_rank{rank}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger
