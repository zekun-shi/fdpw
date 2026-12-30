"""Logging utilities for solver convergence tracking."""

import contextlib
import logging as py_logging

from absl import flags, logging

_FLAGS = flags.FLAGS
with contextlib.suppress(Exception):
  if "showprefixforinfo" in _FLAGS:
    _FLAGS["showprefixforinfo"].value = False


def ensure_plain_absl_logging() -> None:
  """Ensure absl logging emits bare messages without prefixes."""
  logger = logging.get_absl_logger()
  if getattr(logger, "_fdpw_plain_handler", None):
    return
  handler = py_logging.StreamHandler()
  handler.setFormatter(py_logging.Formatter("%(message)s"))
  handler.setLevel(py_logging.NOTSET)
  logger.addHandler(handler)
  logger.propagate = False
  logger._fdpw_plain_handler = handler

  root = py_logging.getLogger()
  for h in root.handlers:
    h.setFormatter(py_logging.Formatter("%(message)s"))


def add_file_handler_to_absl(log_file: str) -> None:
  """Add a file handler to absl logger for Hydra integration.

  Args:
    log_file: Path to the log file (usually from Hydra config)
  """
  logger = logging.get_absl_logger()
  if getattr(logger, "_fdpw_file_handler", None):
    return

  file_handler = py_logging.FileHandler(log_file)
  file_handler.setFormatter(py_logging.Formatter("%(message)s"))
  file_handler.setLevel(py_logging.INFO)
  logger.addHandler(file_handler)
  logger._fdpw_file_handler = file_handler
