"""HTTP client and typed exceptions for the Stitch control service."""

import json
import os
import urllib.error
import urllib.parse
import urllib.request


class StitchError(RuntimeError):
    """Non-2xx or transport error returned by the Stitch control service."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        detail: str = "",
    ):
        super().__init__(message)
        self.status_code = status_code
        self.detail = detail or message


class ModeConflictError(StitchError):
    """HTTP 409 conflict from the control service (start, kind, or version mismatch)."""


class AdapterRejectedError(StitchError):
    """HTTP 422 rejection from the control service (adapter or version failed on engines)."""


def _auth_headers_from_pair(key: str, secret: str) -> dict[str, str]:
    return {
        "Modal-Key": key,
        "Modal-Secret": secret,
        "Authorization": f"Bearer {key}.{secret}",
    }


def _auth_headers_from_token(token: str) -> dict[str, str]:
    for sep in (".", ":"):
        if sep in token:
            parsed_key, parsed_secret = token.split(sep, 1)
            if parsed_key and parsed_secret:
                return _auth_headers_from_pair(parsed_key, parsed_secret)
    return {"Authorization": f"Bearer {token}"}


def _resolve_auth_headers(
    proxy_key: str | None, proxy_secret: str | None
) -> dict[str, str]:
    if (proxy_key is None) != (proxy_secret is None):
        raise ValueError("proxy_key and proxy_secret must both be set")
    if proxy_key and proxy_secret:
        return _auth_headers_from_pair(proxy_key, proxy_secret)
    if token := os.environ.get("MODAL_PROXY_TOKEN"):
        return _auth_headers_from_token(token)
    for key_var, secret_var in (
        ("MODAL_PROXY_TOKEN_ID", "MODAL_PROXY_TOKEN_SECRET"),
        ("MODAL_KEY", "MODAL_SECRET"),
    ):
        key = os.environ.get(key_var)
        secret = os.environ.get(secret_var)
        if key and secret:
            return _auth_headers_from_pair(key, secret)
    if token := os.environ.get("MILES_ROLLOUT_EXTERNAL_API_KEY"):
        return _auth_headers_from_token(token)
    return {}


class StitchClient:
    """Minimal stdlib HTTP client for a Stitch run's Control API."""

    def __init__(
        self,
        control_url: str,
        *,
        proxy_key: str | None = None,
        proxy_secret: str | None = None,
        timeout: float = 300.0,
    ):
        self.control_url = control_url.rstrip("/")
        self.timeout = timeout
        self._auth_headers = _resolve_auth_headers(proxy_key, proxy_secret)

    def info(self) -> dict:
        """Returns pool endpoints (e.g. `inference_url`)."""
        return self._request("GET", "/info")

    def status(
        self,
        *,
        start: int | None = None,
        start_id: str | None = None,
        head: int | None = None,
        publication: dict | None = None,
    ) -> dict:
        """Returns the control service's status (head, serving, gpus, engines, adapters_active)."""
        params: dict[str, str] = {}
        if start is not None:
            params["start"] = str(start)
        if start_id is not None:
            params["start_id"] = start_id
        if head is not None:
            params["head"] = str(head)
        if publication is not None:
            params["publication"] = json.dumps(publication)
        path = f"/status?{urllib.parse.urlencode(params)}" if params else "/status"
        return self._request("GET", path)

    def start(
        self,
        version: int = 0,
        *,
        kind: str = "gpu_delta",
        **extra,
    ) -> dict:
        """Starts or resumes the run (`POST /start`)."""
        body: dict = {"version": version}
        if "publication" in extra:
            publication = extra.pop("publication")
            if publication is not None:
                body["publication"] = publication
            body.update(extra)
        elif kind == "adapters":
            body["publication"] = {"kind": "adapters", **extra}
        elif kind == "gpu_delta":
            if extra:
                body["publication"] = dict(extra)
        else:
            body["publication"] = {"kind": kind, **extra}
        return self._request("POST", "/start", body)

    def publish_version(
        self,
        version: int,
        *,
        start: int,
        start_id: str,
        publication: dict | None = None,
        base_version: int | None = None,
    ) -> dict:
        """Publishes a full-weight delta or single-LoRA version and waits for the barrier."""
        body: dict = {
            "version": version,
            "base_version": version - 1 if base_version is None else base_version,
            "start": start,
            "start_id": start_id,
        }
        if publication is not None:
            body["publication"] = publication
        return self._request("POST", "/versions", body)

    def publish_adapter(
        self,
        *,
        path: str | None = None,
        lora_name: str | None = None,
        weight_version: str | None = None,
        withdrawn: bool = False,
        start: int = -1,
        start_id: str | None = None,
    ) -> dict:
        """Publishes or withdraws one multi-LoRA adapter (inflight or snapshot) and waits for the barrier."""
        if start_id is None:
            raise ValueError("start_id is required")
        return self._request(
            "POST",
            "/adapters",
            {
                "path": path,
                "lora_name": lora_name,
                "weight_version": weight_version,
                "withdrawn": withdrawn,
                "start": start,
                "start_id": start_id,
            },
        )

    def withdraw_adapter(
        self,
        *,
        path: str | None = None,
        lora_name: str | None = None,
        start: int = -1,
        start_id: str | None = None,
    ) -> dict:
        """Withdraws (unloads) one multi-LoRA adapter across serving engines."""
        return self.publish_adapter(
            path=path,
            lora_name=lora_name,
            withdrawn=True,
            start=start,
            start_id=start_id,
        )

    def report_steps(self, seconds: float, waited: float, consumed: int) -> dict:
        """Reports one trainer step to the autoscaler (`POST /steps`)."""
        return self._request(
            "POST",
            "/steps",
            {"seconds": seconds, "waited": waited, "consumed": consumed},
        )

    def report_load(
        self,
        produced: int | None = None,
        *,
        held: float = 0.0,
        lifetime: float | None = None,
    ) -> dict:
        """Reports rollout load to the autoscaler and returns pool capacity (`POST /load`)."""
        body: dict = {}
        if produced is not None:
            body["produced"] = produced
            body["held"] = held
            if lifetime is not None:
                body["lifetime"] = lifetime
        return self._request("POST", "/load", body)

    def _request(self, method: str, path: str, body: dict | None = None) -> dict:
        headers = {"Content-Type": "application/json", **self._auth_headers}
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(
            f"{self.control_url}{path}",
            data=data,
            headers=headers,
            method=method,
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as error:
            detail = _extract_error_detail(error)
            message = f"{method} {path}: HTTP {error.code} {detail}".strip()
            if error.code == 409:
                raise ModeConflictError(
                    message, status_code=409, detail=detail
                ) from None
            if error.code == 422:
                raise AdapterRejectedError(
                    message, status_code=422, detail=detail
                ) from None
            raise StitchError(message, status_code=error.code, detail=detail) from None
        except urllib.error.URLError as error:
            detail = str(error.reason)
            raise StitchError(
                f"{method} {path}: {detail}", status_code=None, detail=detail
            ) from error
        except OSError as error:
            detail = str(error)
            raise StitchError(
                f"{method} {path}: {detail}", status_code=None, detail=detail
            ) from error
        return json.loads(raw) if raw else {}


def _extract_error_detail(error: urllib.error.HTTPError) -> str:
    raw = error.read().decode(errors="replace")
    try:
        parsed = json.loads(raw)
    except ValueError:
        return raw.strip()[:2000]
    if isinstance(parsed, dict) and "detail" in parsed:
        return str(parsed["detail"])
    return raw.strip()[:2000]
