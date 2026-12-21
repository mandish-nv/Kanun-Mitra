"""Service-layer exceptions (map to HTTP 400/403/404/409 in a future API)."""


class ServiceError(Exception):
    """Base class for expected, user-presentable errors."""


class ValidationError(ServiceError):
    pass


class PermissionDenied(ServiceError):
    pass


class NotFound(ServiceError):
    pass


class Conflict(ServiceError):
    pass
