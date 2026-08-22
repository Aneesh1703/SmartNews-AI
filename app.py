import logging
import time
from functools import wraps
from typing import Callable, Any

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def response_logging_decorator(func: Callable[..., Any]) -> Callable[..., Any]:
    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        start_time = time.time()
        try:
            result = func(*args, **kwargs)
            elapsed_time = time.time() - start_time
            logger.info(f"Function '{func.__name__}' executed successfully in {elapsed_time:.2f}s")
            return result
        except Exception as e:
            elapsed_time = time.time() - start_time
            logger.error(f"Function '{func.__name__}' failed in {elapsed_time:.2f}s with error: {str(e)}")
            raise
    return wrapper

def exception_handler_middleware(func: Callable[..., Any]) -> Callable[..., Any]:
    @wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return func(*args, **kwargs)
        except requests.exceptions.ConnectionError as e:
            logger.error(f"Connection error in '{func.__name__}': {str(e)}")
            st.error("Failed to connect to the LLaMA server. Please ensure it's running.")
            return None
        except ValueError as e:
            logger.error(f"Value error in '{func.__name__}': {str(e)}")
            st.error(f"Invalid input or response: {str(e)}")
            return None
        except Exception as e:
            logger.error(f"Unexpected error in '{func.__name__}': {str(e)}")
            st.error(f"An unexpected error occurred: {str(e)}")
            return None
    return wrapper

@response_logging_decorator
@exception_handler_middleware
@response_logging_decorator
@exception_handler_middleware
def local_llama3(prompt: str) -> str:
    headers = {"Content-Type": "application/json"}
    payload = {
        "model": "llama3",
        "prompt": prompt,
        "stream": False
    }
    response = requests.post("http://localhost:11434/api/generate", headers=headers, json=payload)
    try:
        return response.json()['response']
    except requests.exceptions.JSONDecodeError as e:
        raise ValueError(f"Invalid JSON response from LLaMA server: {response.text}") from e

@response_logging_decorator
@exception_handler_middleware
@response_logging_decorator
@exception_handler_middleware
def wrap_prompt_input(x, **kwargs):
    if isinstance(x, dict):
        return local_llama3(x.get("text", x.get("topic", "")))
    return local_llama3(str(x))
