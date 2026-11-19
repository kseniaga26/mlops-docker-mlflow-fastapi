import argparse
import json
import time
import urllib.request
from typing import Any, cast


def get_alerts(prometheus_url: str) -> list[dict[str, Any]]:
    endpoint = f"{prometheus_url.rstrip('/')}/api/v1/alerts"
    with urllib.request.urlopen(endpoint, timeout=5) as response:  # noqa: S310
        payload = json.load(response)
    if payload.get("status") != "success":
        raise RuntimeError(f"Prometheus returned an error: {payload}")
    return cast(list[dict[str, Any]], payload["data"]["alerts"])


def wait_for_alert(
    prometheus_url: str,
    alert_name: str,
    timeout: int,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last_state = "not returned by Prometheus"
    while time.monotonic() < deadline:
        alerts = get_alerts(prometheus_url)
        matching = [
            alert for alert in alerts if alert["labels"].get("alertname") == alert_name
        ]
        if matching:
            last_state = matching[0]["state"]
            if last_state == "firing":
                return matching[0]
        print(f"Waiting for {alert_name}: {last_state}")
        time.sleep(2)
    raise TimeoutError(
        f"Alert {alert_name!r} did not reach firing state within {timeout}s; "
        f"last state: {last_state}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Wait until a Prometheus alert reaches the firing state."
    )
    parser.add_argument("--url", default="http://localhost:9090")
    parser.add_argument("--alert", default="LowModelF1")
    parser.add_argument("--timeout", type=int, default=90)
    args = parser.parse_args()

    alert = wait_for_alert(args.url, args.alert, args.timeout)
    print(json.dumps(alert, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
