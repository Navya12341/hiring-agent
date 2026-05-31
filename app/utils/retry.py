"""
Retry utility with exponential backoff for async functions.
Used primarily when calling external LLM APIs that may transiently fail.
"""

import asyncio
import functools
import random
from typing import Any, Callable, Optional, Tuple, Type

from app.utils.logger import get_logger

logger = get_logger(__name__)


def async_retry(
    max_attempts: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
    backoff_factor: float = 2.0,
    jitter: bool = True,
    exceptions: Tuple[Type[Exception], ...] = (Exception,),
):
    """
    Decorator that retries an async function on failure.

    Args:
        max_attempts:   Total number of attempts (including the first call).
        base_delay:     Initial delay between retries in seconds.
        max_delay:      Maximum delay cap in seconds.
        backoff_factor: Multiplier applied to delay after each failure.
        jitter:         Add random jitter to avoid thundering-herd issues.
        exceptions:     Tuple of exception types that trigger a retry.
    """

    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            delay = base_delay
            last_exc: Optional[Exception] = None

            for attempt in range(1, max_attempts + 1):
                try:
                    return await func(*args, **kwargs)
                except exceptions as exc:
                    last_exc = exc

                    if attempt == max_attempts:
                        logger.error(
                            f"❌ {func.__name__} failed after {max_attempts} attempts: {exc}"
                        )
                        raise

                    sleep_time = min(delay, max_delay)
                    if jitter:
                        sleep_time *= 0.5 + random.random()  # ±50% jitter

                    logger.warning(
                        f"⚠️  {func.__name__} attempt {attempt}/{max_attempts} failed "
                        f"({exc}). Retrying in {sleep_time:.1f}s..."
                    )
                    await asyncio.sleep(sleep_time)
                    delay *= backoff_factor

            raise last_exc  # type: ignore[misc]

        return wrapper

    return decorator
