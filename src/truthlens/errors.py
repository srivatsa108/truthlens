"""One error hierarchy. Each error carries a safe, user-facing message."""

from __future__ import annotations


class TruthLensError(Exception):
    """Base class. `message` is safe to show to users (no paths, no stack)."""

    status_code = 500
    code = "internal_error"

    def __init__(self, message: str = "Something went wrong.") -> None:
        super().__init__(message)
        self.message = message


class ConfigError(TruthLensError):
    code = "config_error"


class ValidationFailed(TruthLensError):
    status_code = 422
    code = "invalid_input"


class UploadRejected(ValidationFailed):
    status_code = 400
    code = "upload_rejected"


class PayloadTooLarge(TruthLensError):
    status_code = 413
    code = "payload_too_large"


class AuthRequired(TruthLensError):
    status_code = 401
    code = "auth_required"


class Forbidden(TruthLensError):
    status_code = 403
    code = "forbidden"


class NotFound(TruthLensError):
    status_code = 404
    code = "not_found"


class Conflict(TruthLensError):
    status_code = 409
    code = "conflict"


class TooManyRequests(TruthLensError):
    status_code = 429
    code = "too_many_requests"


class DecodeError(TruthLensError):
    status_code = 422
    code = "decode_error"


class ModelUnavailable(TruthLensError):
    status_code = 503
    code = "model_unavailable"


class IntegrityError(TruthLensError):
    status_code = 500
    code = "integrity_error"


class ModelFrozen(Conflict):
    code = "model_frozen"
