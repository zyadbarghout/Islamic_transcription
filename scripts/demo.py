"""Create a demo lecture and sample transcript against a running ILTP server."""

import json
from urllib.request import Request, urlopen

BASE = "http://localhost:8000/api"


def post(path: str, payload: dict | None = None) -> dict | list:
    request = Request(
        BASE + path,
        data=json.dumps(payload or {}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    return json.load(urlopen(request))


lecture = post(
    "/lectures",
    {"title": "Friday Khutbah", "speaker": "Imam Ahmad", "languages": ["en", "de", "fr", "tr"]},
)
post(f"/lectures/{lecture['id']}/demo")
print(f"Moderator: http://localhost:8000/?lecture={lecture['id']}")
print(f"Audience:  http://localhost:8000/audience?lecture={lecture['id']}")
