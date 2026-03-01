"""
Lambda Cloud H100 provisioning script.

Uses LAMBDA_API_KEY to provision an H100 GPU instance for training.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time

import requests
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

LAMBDA_API_BASE = "https://cloud.lambdalabs.com/api/v1"


def get_api_key() -> str:
    key = os.getenv("LAMBDA_API_KEY")
    if not key:
        logger.error("LAMBDA_API_KEY not set in .env")
        sys.exit(1)
    return key


def list_instance_types(api_key: str) -> list[dict]:
    """List available instance types."""
    resp = requests.get(
        f"{LAMBDA_API_BASE}/instance-types",
        auth=(api_key, ""),
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json().get("data", {})
    available = []
    for name, info in data.items():
        regions = info.get("regions_with_capacity_available", [])
        if regions:
            available.append({
                "name": name,
                "description": info.get("instance_type", {}).get("description", ""),
                "price_cents_per_hour": info.get("instance_type", {}).get("price_cents_per_hour", 0),
                "gpu_count": info.get("instance_type", {}).get("specs", {}).get("gpus", 0),
                "regions": [r.get("name", "") for r in regions],
            })
    return available


def launch_instance(
    api_key: str,
    instance_type: str = "gpu_1x_h100_sxm5",
    region: str | None = None,
    ssh_key_names: list[str] | None = None,
    name: str = "ra-engine-training",
) -> dict:
    """Launch a Lambda H100 instance."""
    # Find available region if not specified
    if not region:
        types = list_instance_types(api_key)
        h100_types = [t for t in types if "h100" in t["name"].lower()]
        if not h100_types:
            logger.error("No H100 instances available. Available types: %s",
                         [t["name"] for t in types])
            sys.exit(1)
        # Use first available H100 type and region
        instance_type = h100_types[0]["name"]
        region = h100_types[0]["regions"][0]
        logger.info("Auto-selected: %s in %s", instance_type, region)

    payload = {
        "region_name": region,
        "instance_type_name": instance_type,
        "name": name,
    }

    if ssh_key_names:
        payload["ssh_key_names"] = ssh_key_names

    resp = requests.post(
        f"{LAMBDA_API_BASE}/instance-operations/launch",
        auth=(api_key, ""),
        json=payload,
        timeout=60,
    )

    if resp.status_code != 200:
        logger.error("Failed to launch: %s %s", resp.status_code, resp.text)
        sys.exit(1)

    data = resp.json().get("data", {})
    instance_ids = data.get("instance_ids", [])
    logger.info("Launched instance(s): %s", instance_ids)
    return data


def get_instance(api_key: str, instance_id: str) -> dict:
    """Get instance details."""
    resp = requests.get(
        f"{LAMBDA_API_BASE}/instances/{instance_id}",
        auth=(api_key, ""),
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json().get("data", {})


def wait_for_active(api_key: str, instance_id: str, timeout_seconds: int = 600) -> dict:
    """Wait for instance to become active."""
    start = time.time()
    while time.time() - start < timeout_seconds:
        info = get_instance(api_key, instance_id)
        status = info.get("status", "unknown")
        logger.info("Instance %s status: %s", instance_id, status)
        if status == "active":
            ip = info.get("ip", "unknown")
            logger.info("Instance active! IP: %s", ip)
            return info
        if status in ("terminated", "error"):
            logger.error("Instance failed: %s", status)
            sys.exit(1)
        time.sleep(15)

    logger.error("Timeout waiting for instance to become active")
    sys.exit(1)


def terminate_instance(api_key: str, instance_id: str) -> None:
    """Terminate an instance."""
    resp = requests.post(
        f"{LAMBDA_API_BASE}/instance-operations/terminate",
        auth=(api_key, ""),
        json={"instance_ids": [instance_id]},
        timeout=30,
    )
    resp.raise_for_status()
    logger.info("Terminated instance: %s", instance_id)


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Lambda Cloud H100 provisioning")
    sub = parser.add_subparsers(dest="action")

    sub.add_parser("list", help="List available instance types")

    p = sub.add_parser("launch", help="Launch H100 instance")
    p.add_argument("--type", default="gpu_1x_h100_sxm5")
    p.add_argument("--region", default=None)
    p.add_argument("--name", default="ra-engine-training")
    p.add_argument("--ssh-keys", nargs="*")

    p = sub.add_parser("status", help="Get instance status")
    p.add_argument("instance_id")

    p = sub.add_parser("terminate", help="Terminate instance")
    p.add_argument("instance_id")

    args = parser.parse_args()
    api_key = get_api_key()

    if args.action == "list":
        types = list_instance_types(api_key)
        if not types:
            print("No GPU instances currently available.")
        for t in types:
            price = t["price_cents_per_hour"] / 100
            print(f"  {t['name']}: ${price:.2f}/hr | GPUs: {t['gpu_count']} | Regions: {', '.join(t['regions'])}")

    elif args.action == "launch":
        result = launch_instance(api_key, args.type, args.region, args.ssh_keys, args.name)
        instance_ids = result.get("instance_ids", [])
        if instance_ids:
            info = wait_for_active(api_key, instance_ids[0])
            print(json.dumps(info, indent=2))

    elif args.action == "status":
        info = get_instance(api_key, args.instance_id)
        print(json.dumps(info, indent=2))

    elif args.action == "terminate":
        terminate_instance(api_key, args.instance_id)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
