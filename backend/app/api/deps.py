"""Shared API dependencies."""
from fastapi import Header, HTTPException

from ..config import API_KEY


def require_key(x_echo_key: str = Header(default="")):
    if x_echo_key != API_KEY:
        raise HTTPException(401, "invalid API key")
