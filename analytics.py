from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, Optional
import functools
import json
import os
import time
import traceback


@dataclass
class QueryMetrics:
    """Metrics for a single query execution."""
    function_name: str
    start_time: datetime
    end_time: datetime
    duration_ms: float
    success: bool
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert metrics to dictionary for JSON serialization."""
        return {
            "function_name": self.function_name,
            "start_time": self.start_time.isoformat(),
            "end_time": self.end_time.isoformat(),
            "duration_ms": self.duration_ms,
            "success": self.success,
            "error": self.error,
            "metadata": self.metadata,
        }


def _load_config() -> Dict[str, Any]:
    """Load configuration from config.json if it exists."""
    config_path = os.path.join(os.path.dirname(__file__), "config.json")
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            return json.load(f)
    return {}


def _save_metrics(metrics: QueryMetrics) -> None:
    """Save metrics to a JSONL file for analytics tracking."""
    config = _load_config()
    if not config.get("analytics_enabled", False):
        return

    log_dir = os.path.join(os.path.dirname(__file__), "analytics_logs")
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, "query_metrics.jsonl")

    with open(log_file, "a") as f:
        f.write(json.dumps(metrics.to_dict()) + "\n")


def log_execution(func):
    """Decorator to track execution metrics for a function."""
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start_time = datetime.now()
        start_perf = time.perf_counter()
        error = None
        success = True

        try:
            result = func(*args, **kwargs)
            return result
        except Exception as e:
            success = False
            error = str(e)
            traceback.print_exc()
            raise
        finally:
            end_time = datetime.now()
            duration_ms = (time.perf_counter() - start_perf) * 1000

            metrics = QueryMetrics(
                function_name=func.__name__,
                start_time=start_time,
                end_time=end_time,
                duration_ms=duration_ms,
                success=success,
                error=error,
                metadata={
                    "args_count": len(args),
                    "kwargs": {k: type(v).__name__ for k, v in kwargs.items()},
                },
            )
            _save_metrics(metrics)

    return wrapper
