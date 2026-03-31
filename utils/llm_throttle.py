"""
LLM Throttling and Concurrency Control

This module provides a global mechanism to limit the rate of requests (RPM) 
and the number of concurrent calls to language models, preventing API 
timeouts and rate limit errors.
"""

import asyncio
import time
import logging
from typing import Optional

# Global throttle instance
_global_throttle = None

class LLMThrottle:
    """
    Manages global rate limiting and concurrency for LLM calls.
    Uses an asyncio.Semaphore for concurrency and a time-based delay for RPM.
    """
    
    def __init__(self, max_concurrency: int = 2, delay_between_calls: float = 1.5):
        """
        Initialize the throttle.
        
        Args:
            max_concurrency: Maximum number of concurrent LLM requests.
            delay_between_calls: Minimum delay in seconds between request starts 
                                to stay within RPM limits (e.g., 1.5s for 40 RPM).
        """
        self.semaphore = asyncio.Semaphore(max_concurrency)
        self.delay_between_calls = delay_between_calls
        self.last_call_time = 0.0
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(logging.INFO)
        
    async def wait_if_needed(self):
        """
        Acquires the concurrency semaphore and waits to satisfy the RPM delay.
        Should be used as an async context manager or called before an LLM request.
        """
        async with self.semaphore:
            current_time = time.time()
            elapsed = current_time - self.last_call_time
            
            if elapsed < self.delay_between_calls:
                wait_time = self.delay_between_calls - elapsed
                self.logger.info(f"⏳ Throttling LLM request: waiting {wait_time:.2f}s to respect RPM limits...")
                await asyncio.sleep(wait_time)
            
            self.last_call_time = time.time()
            return True

    async def throttle(self):
        """
        Context manager version.
        
        Example:
            async with llm_throttle.throttle():
                response = await call_llm(...)
        """
        return self

    async def __aenter__(self):
        await self.semaphore.acquire()
        current_time = time.time()
        elapsed = current_time - self.last_call_time
        
        if elapsed < self.delay_between_calls:
            wait_time = self.delay_between_calls - elapsed
            # Use print as well since logger might not be configured in some contexts
            print(f"⏳ Throttling LLM request: waiting {wait_time:.2f}s...")
            await asyncio.sleep(wait_time)
        
        self.last_call_time = time.time()
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        self.semaphore.release()


def get_throttle(max_concurrency: int = 2, delay: float = 1.5) -> LLMThrottle:
    """Get or create the global throttle instance."""
    global _global_throttle
    if _global_throttle is None:
        _global_throttle = LLMThrottle(max_concurrency, delay)
    return _global_throttle


def update_global_throttle(max_concurrency: int, delay: float):
    """Update the global throttle with new settings."""
    global _global_throttle
    if _global_throttle is not None:
        # Re-initialize semaphore if concurrency changed
        if _global_throttle.semaphore._value + len(_global_throttle.semaphore._waiters) != max_concurrency:
             _global_throttle.semaphore = asyncio.Semaphore(max_concurrency)
        _global_throttle.delay_between_calls = delay
    else:
        _global_throttle = LLMThrottle(max_concurrency, delay)
