import os
import sys
import time
from functools import wraps


class sync_timer:
    """Synchronized timer to measure execution time (CUDA-synchronized when PyTorch CUDA is active, else wall-clock).

    :class:`sync_timer` can be used as a context manager or a decorator.

    Example as context manager:

    .. code-block:: python

        with sync_timer('name'):
            run()

    Example as decorator:

    .. code-block:: python

        @sync_timer('name')
        def run():
            pass

    Args:
        name (str, optional): name of the timer. Defaults to None.
        flag_env (str, optional): environment variable to check if logging is enabled. Defaults to "TIMER".
        logger_func (Callable, optional): function to log the result. Defaults to ``print``.

    Note:
        Set environment variable ``$flag_env`` to ``1`` to enable logging (default: ``TIMER=1``).
    """

    def __init__(self, name=None, flag_env="TIMER", logger_func=print):
        self.name = name
        self.flag_env = flag_env
        self.logger_func = logger_func
        self._use_cuda = False

    def __enter__(self):
        if os.environ.get(self.flag_env, "0") == "1":
            torch_mod = sys.modules.get("torch")
            if torch_mod is not None and torch_mod.cuda.is_available():
                self._use_cuda = True
                self.start = torch_mod.cuda.Event(enable_timing=True)
                self.end = torch_mod.cuda.Event(enable_timing=True)
                self.start.record()
            else:
                self._use_cuda = False
                self._t0 = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_value, exc_tb):
        if os.environ.get(self.flag_env, "0") == "1":
            if self._use_cuda:
                import torch

                self.end.record()
                torch.cuda.synchronize()
                elapsed_s = self.start.elapsed_time(self.end) / 1000.0
            else:
                elapsed_s = time.perf_counter() - self._t0
            if self.name is not None:
                self.logger_func(f"{self.name} takes {elapsed_s:.3f} s")

    def __call__(self, func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            with self:
                result = func(*args, **kwargs)
            return result

        return wrapper
