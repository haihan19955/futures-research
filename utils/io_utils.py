"""Input/output utilities for data persistence."""
import json
import pickle
from pathlib import Path
from typing import Any, Dict


def ensure_dir(path: Path) -> Path:
    """
    Ensure directory exists, create if it doesn't.

    Args:
        path: Directory path

    Returns:
        Path object
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_pickle(obj: Any, file_path: Path) -> None:
    """
    Save object to pickle file.

    Args:
        obj: Object to save
        file_path: Output file path
    """
    file_path = Path(file_path)
    ensure_dir(file_path.parent)

    with open(file_path, 'wb') as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_pickle(file_path: Path) -> Any:
    """
    Load object from pickle file.

    Args:
        file_path: Input file path

    Returns:
        Loaded object

    Raises:
        FileNotFoundError: If file doesn't exist
    """
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"Pickle file not found: {file_path}")

    with open(file_path, 'rb') as f:
        return pickle.load(f)


def save_json(data: Dict[str, Any], file_path: Path, indent: int = 2) -> None:
    """
    Save dictionary to JSON file.

    Args:
        data: Dictionary to save
        file_path: Output file path
        indent: JSON indentation level
    """
    file_path = Path(file_path)
    ensure_dir(file_path.parent)

    with open(file_path, 'w') as f:
        json.dump(data, f, indent=indent, default=str)


def load_json(file_path: Path) -> Dict[str, Any]:
    """
    Load dictionary from JSON file.

    Args:
        file_path: Input file path

    Returns:
        Loaded dictionary

    Raises:
        FileNotFoundError: If file doesn't exist
    """
    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"JSON file not found: {file_path}")

    with open(file_path, 'r') as f:
        return json.load(f)


def get_file_size(file_path: Path) -> int:
    """
    Get file size in bytes.

    Args:
        file_path: File path

    Returns:
        File size in bytes
    """
    return Path(file_path).stat().st_size


def get_file_age_days(file_path: Path) -> float:
    """
    Get file age in days.

    Args:
        file_path: File path

    Returns:
        File age in days
    """
    import time
    file_path = Path(file_path)
    file_time = file_path.stat().st_mtime
    current_time = time.time()
    age_seconds = current_time - file_time
    return age_seconds / (24 * 3600)
