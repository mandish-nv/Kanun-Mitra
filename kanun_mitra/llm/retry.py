"""Retry helper for rate-limited LLM API calls."""
import logging
import random
import time


def _execute_with_retry(func, retries=3, initial_delay=2):
    """
    Helper to retry API calls with exponential backoff on 429 errors.
    """
    delay = initial_delay
    for attempt in range(retries):
        try:
            return func()
        except Exception as e:
            # Check for Rate Limit (429) or Service Unavailable (503)
            error_str = str(e)
            if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str:
                if attempt == retries - 1:
                    logging.error(f"Max retries reached for API call. Error: {e}")
                    raise e
                
                # Jitter adds randomness to prevent thundering herd problem
                sleep_time = delay + random.uniform(0, 1)
                logging.warning(f"Rate limit hit (429). Retrying in {sleep_time:.2f}s... (Attempt {attempt+1}/{retries})")
                time.sleep(sleep_time)
                delay *= 2  # Exponential backoff
            else:
                # If it's not a rate limit error, raise immediately
                raise e
