# SPDX-License-Identifier: AGPL-3.0-only

from .factory_base import Factory, seeder

NAME = "device-matrix-laptop"
PATH = "/home/matrix/shop"
OFFLINE = "Its owner is told that the device is not connected; nobody else learns that it exists."


@seeder("device")
def seed_device(account) -> dict[str, str]:
    from storage import devices_db as db
    from storage.studio_db import upsert_chat_project
    from utils.account_context import run_as

    def seed() -> None:
        db.add_device("matrix.device", NAME, "linux", b"k" * 32)
        for project_id in ("matrix-on-device", "matrix-here"):
            upsert_chat_project(
                {
                    "id": project_id,
                    "name": project_id,
                    "instructions": "",
                    "createdAt": 1,
                    "updatedAt": 1,
                }
            )
        db.place_project("matrix-on-device", "matrix.device", "root", "shop", PATH)

    run_as(account, seed)
    return {"device_id": "matrix.device", "project_id": "matrix-on-device"}


FACTORIES = {
    "routes.devices:PATCH:/{device_id}": Factory(
        "device", {"name": "Renamed"}, fragment = "Renamed", absent = NAME
    ),
    "routes.devices:DELETE:/{device_id}": Factory("device", fragment = "removed", absent = NAME),
    "routes.devices:POST:/{device_id}/folders": Factory(
        "device", {"rootId": "root"}, 409, fragment = NAME, absent = NAME, reason = OFFLINE
    ),
    "routes.devices:PUT:/projects/{project_id}": Factory(
        "device",
        {"deviceId": "matrix.device", "rootId": "root"},
        409,
        fragment = NAME,
        absent = NAME,
        reason = OFFLINE,
        extra_params = {"project_id": "matrix-here"},
    ),
    "routes.devices:DELETE:/projects/{project_id}": Factory(
        "device", fragment = "released", absent = PATH, query = {"force": "true"}
    ),
    "routes.devices:POST:/projects/{project_id}/deletions": Factory(
        "device", {"confirm": None}, 409, fragment = NAME, absent = NAME, reason = OFFLINE
    ),
    "routes.devices:POST:/projects/{project_id}/sync": Factory(
        "device", None, 409, fragment = NAME, absent = NAME, reason = OFFLINE
    ),
}

_SIGNED = (
    "Called by a device, not by an account: every request carries the signature of the device's own "
    "session, and tests/test_ganjalf_devices.py refuses forged, repeated and foreign ones."
)
SKIPPED: dict[str, str] = {
    "routes.devices:POST:/link/result/{order_id}": _SIGNED,
    "routes.devices:POST:/link/content/{order_id}": _SIGNED,
}
