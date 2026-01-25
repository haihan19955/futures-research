"""Cache manager for data persistence."""
import hashlib
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional, Any
import pandas as pd

from ...utils import (
    get_logger,
    save_pickle,
    load_pickle,
    get_file_age_days,
    ensure_dir,
)

logger = get_logger(__name__)


class CacheManager:
    """
    Manages local caching of market data.

    Caches data to avoid repeated expensive I/O operations.
    """

    def __init__(
        self,
        cache_dir: Path,
        enabled: bool = True,
        expiry_days: int = 7,
    ):
        """
        Initialize cache manager.

        Args:
            cache_dir: Directory for cache files
            enabled: Whether caching is enabled
            expiry_days: Number of days before cache expires
        """
        self.cache_dir = Path(cache_dir)
        self.enabled = enabled
        self.expiry_days = expiry_days

        if self.enabled:
            ensure_dir(self.cache_dir)
            logger.info(f"Cache enabled: {self.cache_dir}")

    def get(
        self,
        key: str,
        default: Optional[Any] = None,
    ) -> Optional[Any]:
        """
        Get cached data.

        Args:
            key: Cache key
            default: Default value if not cached

        Returns:
            Cached data or default
        """
        if not self.enabled:
            return default

        cache_file = self._get_cache_file(key)

        if not cache_file.exists():
            logger.debug(f"Cache miss: {key}")
            return default

        # Check if cache is expired
        if self._is_expired(cache_file):
            logger.debug(f"Cache expired: {key}")
            cache_file.unlink()  # Delete expired cache
            return default

        try:
            data = load_pickle(cache_file)
            logger.debug(f"Cache hit: {key}")
            return data
        except Exception as e:
            logger.warning(f"Failed to load cache {key}: {e}")
            return default

    def set(self, key: str, data: Any) -> None:
        """
        Cache data.

        Args:
            key: Cache key
            data: Data to cache
        """
        if not self.enabled:
            return

        cache_file = self._get_cache_file(key)

        try:
            save_pickle(data, cache_file)
            logger.debug(f"Cached: {key}")
        except Exception as e:
            logger.warning(f"Failed to cache {key}: {e}")

    def invalidate(self, key: str) -> None:
        """
        Invalidate (delete) cached data.

        Args:
            key: Cache key
        """
        cache_file = self._get_cache_file(key)

        if cache_file.exists():
            cache_file.unlink()
            logger.debug(f"Invalidated cache: {key}")

    def clear(self) -> None:
        """Clear all cache files."""
        if not self.enabled:
            return

        cache_files = list(self.cache_dir.glob("*.pkl"))
        for cache_file in cache_files:
            cache_file.unlink()

        logger.info(f"Cleared {len(cache_files)} cache files")

    def clear_expired(self) -> int:
        """
        Clear expired cache files.

        Returns:
            Number of files cleared
        """
        if not self.enabled:
            return 0

        cache_files = list(self.cache_dir.glob("*.pkl"))
        cleared_count = 0

        for cache_file in cache_files:
            if self._is_expired(cache_file):
                cache_file.unlink()
                cleared_count += 1

        if cleared_count > 0:
            logger.info(f"Cleared {cleared_count} expired cache files")

        return cleared_count

    def get_cache_stats(self) -> dict:
        """
        Get cache statistics.

        Returns:
            Dictionary with cache stats
        """
        if not self.enabled:
            return {
                "enabled": False,
                "total_files": 0,
                "total_size_mb": 0,
            }

        cache_files = list(self.cache_dir.glob("*.pkl"))
        total_size = sum(f.stat().st_size for f in cache_files)

        return {
            "enabled": True,
            "cache_dir": str(self.cache_dir),
            "total_files": len(cache_files),
            "total_size_mb": total_size / (1024 * 1024),
            "expiry_days": self.expiry_days,
        }

    def _get_cache_file(self, key: str) -> Path:
        """
        Get cache file path for key.

        Args:
            key: Cache key

        Returns:
            Path to cache file
        """
        # Hash key to create filename
        key_hash = hashlib.md5(key.encode()).hexdigest()
        return self.cache_dir / f"{key_hash}.pkl"

    def _is_expired(self, cache_file: Path) -> bool:
        """
        Check if cache file is expired.

        Args:
            cache_file: Path to cache file

        Returns:
            True if expired
        """
        age_days = get_file_age_days(cache_file)
        return age_days > self.expiry_days

    def make_key(self, *args, **kwargs) -> str:
        """
        Create cache key from arguments.

        Args:
            *args: Positional arguments
            **kwargs: Keyword arguments

        Returns:
            Cache key string
        """
        # Convert args and kwargs to string
        parts = [str(arg) for arg in args]
        parts.extend(f"{k}={v}" for k, v in sorted(kwargs.items()))
        return "|".join(parts)


def cached_loader(
    cache_manager: CacheManager,
    loader_func: callable,
    *args,
    **kwargs
) -> Any:
    """
    Decorator-style function for cached data loading.

    Args:
        cache_manager: CacheManager instance
        loader_func: Function to load data
        *args: Arguments for loader_func
        **kwargs: Keyword arguments for loader_func

    Returns:
        Loaded data (from cache or fresh)
    """
    # Create cache key
    cache_key = cache_manager.make_key(
        loader_func.__name__,
        *args,
        **kwargs
    )

    # Try to get from cache
    data = cache_manager.get(cache_key)

    if data is not None:
        return data

    # Load fresh data
    data = loader_func(*args, **kwargs)

    # Cache it
    cache_manager.set(cache_key, data)

    return data
