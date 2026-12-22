"""Map service-layer errors to HTTP responses; never leak internals on unexpected errors."""
import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from kanun_mitra.services.errors import Conflict, NotFound, PermissionDenied, ServiceError, ValidationError

_STATUS = {ValidationError: 422, PermissionDenied: 403, NotFound: 404, Conflict: 409}


def install_error_handlers(app: FastAPI) -> None:
    @app.exception_handler(ServiceError)
    async def _service_error(request: Request, exc: ServiceError):
        code = next((c for cls, c in _STATUS.items() if isinstance(exc, cls)), 400)
        return JSONResponse(status_code=code, content={"detail": str(exc)})

    @app.exception_handler(Exception)
    async def _unexpected(request: Request, exc: Exception):
        logging.exception(f"Unhandled error on {request.method} {request.url.path}")
        return JSONResponse(status_code=500, content={"detail": "Internal server error."})
