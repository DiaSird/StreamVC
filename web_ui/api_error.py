"""Error type shared by the web UI server modules."""

from __future__ import annotations

from http import HTTPStatus


class ApiError(Exception):
    """Error shown to the user.

    `code` is a key that the browser translates (translations/*.json,
    "err.<code>"); `detail` is inserted into the translated message.
    """

    def __init__(
        self, code: str, detail: str = "", status: HTTPStatus = HTTPStatus.BAD_REQUEST
    ) -> None:
        super().__init__(f"{code}: {detail}" if detail else code)
        self.code = code
        self.detail = detail
        self.status = status

    def payload(self) -> dict:
        return {"error": str(self), "code": self.code, "detail": self.detail}
