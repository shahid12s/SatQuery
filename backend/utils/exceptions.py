"""
SatQuery Custom Exceptions and Error Handling
"""
from typing import Any, Optional


class SatQueryException(Exception):
    """Base exception for all SatQuery backend errors."""
    def __init__(self, message: str, status_code: int = 500, detail: Optional[Any] = None):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.detail = detail


class InvalidImageException(SatQueryException):
    """Raised when uploaded image is missing, empty, or unparseable."""
    def __init__(self, message: str = "Invalid or unparseable image file.", detail: Optional[Any] = None):
        super().__init__(message, status_code=400, detail=detail)


class FileTooLargeException(SatQueryException):
    """Raised when uploaded file exceeds maximum allowed size."""
    def __init__(self, message: str = "Uploaded file exceeds maximum permitted size.", detail: Optional[Any] = None):
        super().__init__(message, status_code=413, detail=detail)


class ModelNotAvailableException(SatQueryException):
    """Raised when a requested model is not loaded or missing necessary artifacts."""
    def __init__(self, message: str = "Requested model is currently unavailable.", detail: Optional[Any] = None):
        super().__init__(message, status_code=503, detail=detail)


class ModelInferenceException(SatQueryException):
    """Raised when an error occurs during model forward pass or generation."""
    def __init__(self, message: str = "An error occurred during model inference.", detail: Optional[Any] = None):
        super().__init__(message, status_code=500, detail=detail)


class OutOfMemoryException(SatQueryException):
    """Raised when CUDA/CPU runs out of memory during inference."""
    def __init__(self, message: str = "Inference server out of memory. Please retry later.", detail: Optional[Any] = None):
        super().__init__(message, status_code=503, detail=detail)
