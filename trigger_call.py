import os
import requests
from dotenv import load_dotenv

load_dotenv()

# Default: dev server. Override with BASE_URL for another host, or BASE_URL="" for localhost
# No trailing slash - FastAPI route is POST /call-route (trailing slash can cause 405)
default_base = "https://api.example.com"
base_env = os.getenv("BASE_URL")
base = (base_env if base_env is not None else default_base).rstrip("/")

def build_url(base_value: str) -> str:
    if base_value:
        return f"{base_value}/call-route"
    port = int(os.getenv("FLASK_PORT", 8044))
    return f"http://localhost:{port}/call-route"

url = build_url(base)

payload = {
    "phone_numbers": ["+91 90000 00000"],  # E.164 format
    "name": "Dev"
}
headers = {
    "Content-Type": "application/json",
}

def do_post(target_url: str) -> requests.Response:
    return requests.post(
        target_url,
        json=payload,
        headers=headers,
        allow_redirects=False,  # redirects often turn POST into GET and cause 405
        timeout=30,
    )

try:
    response = do_post(url)
    print(f"URL: {url}")
    print(f"Status Code: {response.status_code}")
    print(f"Response: {response.text}")
    if response.status_code == 405:
        print("(405 = Method Not Allowed: ensure URL has no trailing slash and server allows POST)")

    # If using the default dev server and it returns a gateway error, try local as a fallback.
    if response.status_code in {502, 503, 504} and base_env is None:
        local_url = build_url("")
        if local_url != url:
            print(f"\nGateway error from dev server. Trying local: {local_url}")
            response = do_post(local_url)
            print(f"Status Code: {response.status_code}")
            print(f"Response: {response.text}")
except requests.exceptions.HTTPError as e:
    print(f"HTTP Error: {e}")
    if e.response is not None:
        print(f"Status: {e.response.status_code}, Body: {e.response.text}")
except Exception as e:
    print(f"Error: {e}")
