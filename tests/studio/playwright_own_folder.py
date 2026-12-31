# SPDX-License-Identifier: AGPL-3.0-only

"""A project whose files stay in a folder of the computer the page is open on, with no program installed.

Runs on a disposable Studio (STUDIO_E2E_URL, STUDIO_E2E_OWNER_PASSWORD) and skips without one. The folder is a real one
of the browser (its private file system): only the system's window to choose it, which no test can press, is replaced."""

from __future__ import annotations

import json
import os
import re
import secrets
import sys
import time
import urllib.error
import urllib.request

from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import expect, sync_playwright

BASE_URL = os.environ.get("STUDIO_E2E_URL", "http://127.0.0.1:8000").rstrip("/")
PASSWORD = os.environ.get("STUDIO_E2E_OWNER_PASSWORD")
ART_DIR = os.environ.get("PW_ART_DIR")

FOLDER = """
window.showDirectoryPicker = async () =>
  (await navigator.storage.getDirectory()).getDirectoryHandle('bottega', { create: true });
window.__folder = {
  async at(path, create) {
    const parts = path.split('/'); const name = parts.pop();
    let dir = await window.showDirectoryPicker();
    for (const part of parts) dir = await dir.getDirectoryHandle(part, { create });
    return [dir, name];
  },
  async write(path, text) {
    const [dir, name] = await this.at(path, true);
    const out = await (await dir.getFileHandle(name, { create: true })).createWritable();
    await out.write(text); await out.close();
  },
  async read(path) {
    try { const [dir, name] = await this.at(path, false);
      return await (await (await dir.getFileHandle(name)).getFile()).text(); }
    catch { return null; }
  },
};
"""


def api(
    method: str,
    path: str,
    token: str | None = None,
    body: dict | None = None,
) -> dict:
    request = urllib.request.Request(
        BASE_URL + path, data = None if body is None else json.dumps(body).encode(), method = method
    )
    request.add_header("Content-Type", "application/json")
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout = 60) as response:
        return json.loads(response.read() or b"{}")


def until(
    check,
    what: str,
    seconds: float = 30,
):
    ends = time.monotonic() + seconds
    while time.monotonic() < ends:
        if found := check():
            return found
        time.sleep(0.3)
    raise AssertionError(f"not in {seconds:g} s: {what}")


def login(username: str, password: str) -> dict:
    return api("POST", "/api/auth/login", body = {"username": username, "password": password})


def main() -> None:
    owner = login("unsloth", PASSWORD)
    works_in_a_folder(owner, "owner")
    # Whoever comes from outside is not the owner, and the files of their projects are kept elsewhere on the server.
    guest, password = f"folder-{secrets.token_hex(3)}", secrets.token_urlsafe(18)
    made = api("POST", "/api/accounts", owner["access_token"], {"username": guest})
    try:
        first = login(guest, made["setup_code"])
        api(
            "POST",
            "/api/auth/change-password",
            first["access_token"],
            {"current_password": made["setup_code"], "new_password": password},
        )
        works_in_a_folder(login(guest, password), "guest")
    finally:
        api(
            "DELETE",
            f"/api/accounts/{made['account']['account_id']}",
            login("unsloth", PASSWORD)["access_token"],
        )


def works_in_a_folder(session: dict, who: str) -> None:
    token = session["access_token"]
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel = os.environ.get("PW_CHANNEL") or None)
        context = browser.new_context(viewport = {"width": 1200, "height": 950}, locale = "en-US")
        context.add_init_script(FOLDER)
        context.add_init_script(
            f"localStorage.setItem('unsloth_auth_token', {json.dumps(token)});"
            f"localStorage.setItem('unsloth_auth_refresh_token', {json.dumps(session['refresh_token'])});"
        )
        page = context.new_page()
        page.goto(f"{BASE_URL}/chat")
        page.evaluate("window.__folder.write('note.txt', 'from the file manager')")

        name = page.get_by_label("Project name")
        # The sidebar is drawn again when the projects arrive: a key pressed on the button before that goes nowhere.
        for _ in range(10):
            page.get_by_role("button", name = "New project", exact = True).first.press("Enter")
            try:
                name.wait_for(timeout = 3_000)
                break
            except PlaywrightTimeoutError:
                continue
        name.fill("Bottega")
        page.locator('[data-location="device"]').click()
        # Without a folder the reason is there to read, with a way out.
        expect(page.get_by_text("To create the project, choose a folder")).to_be_visible()
        page.get_by_test_id("own-folder").click()
        expect(page.get_by_title("bottega")).to_be_visible(timeout = 20_000)
        if ART_DIR:
            page.screenshot(path = f"{ART_DIR}/{who}-chosen.png")
        page.get_by_role("button", name = "Create project", exact = True).click()

        def placed():
            projects = api("GET", "/api/devices", token)["projects"]
            return next((one for one in projects if one["state"] == "ready"), None)

        project = until(placed, "the project is on this browser")
        chip = page.get_by_test_id("project-device-chip")
        expect(chip).to_have_attribute("data-device-state", "ready", timeout = 20_000)
        if ART_DIR:
            page.screenshot(path = f"{ART_DIR}/{who}-project.png")

        def sync() -> dict:
            return api("POST", f"/api/devices/projects/{project['projectId']}/sync", token)

        # The user goes on with the file manager; what Ganjalf has is what is in the folder.
        page.evaluate("window.__folder.write('src/main.py', 'print(1)')")
        assert sync()["state"] == "ready"
        files = api("GET", f"/api/inference/sandbox/project-{project['projectId']}", token)
        assert "main.py" in json.dumps(files) and "note.txt" in json.dumps(files), files

        # Another page of Ganjalf goes on when this one is closed.
        second = context.new_page()
        second.goto(f"{BASE_URL}/chat")
        page.close()
        second.evaluate("window.__folder.write('later.txt', 'x')")

        def handed_over() -> bool:
            try:
                return sync()["state"] == "ready"
            except urllib.error.HTTPError:  # nobody is there for a moment
                return False

        until(handed_over, "the other page took over")
        files = api("GET", f"/api/inference/sandbox/project-{project['projectId']}", token)
        assert "later.txt" in json.dumps(files), files
        # And after a reload, without asking anything.
        second.reload()
        until(handed_over, "it is there again after a reload")

        # A project that exists: a folder chosen in its dialog is not lost when what is pressed is the dialog's own Save.
        api("DELETE", f"/api/devices/projects/{project['projectId']}", token)
        assert api("GET", "/api/devices", token)["projects"] == []
        second.goto(f"{BASE_URL}/chat?project={project['projectId']}")
        second.get_by_role("button", name = "Project options", exact = True).last.click()
        second.get_by_role("menuitem", name = re.compile("^(Edit|Project settings)")).click()
        second.get_by_role("button", name = "Move to a device").click()
        second.get_by_test_id("own-folder").click()
        expect(second.get_by_title("bottega", exact = True)).to_be_visible(timeout = 20_000)
        second.get_by_role("button", name = "Save", exact = True).click()
        expect(second.get_by_role("dialog")).to_have_count(0, timeout = 20_000)
        until(placed, "Save put the project in the folder")

        # Removed in Ganjalf: out at once, and the folder is as it was.
        (device,) = api("GET", "/api/devices", token)["devices"]
        api("DELETE", f"/api/devices/{device['id']}", token)
        time.sleep(3)
        assert api("GET", "/api/devices", token)["devices"] == []
        assert second.evaluate("window.__folder.read('note.txt')") == "from the file manager"
        browser.close()
    print(f"own folder, {who}: ok")


if __name__ == "__main__":
    if not PASSWORD:
        print("skipped: STUDIO_E2E_OWNER_PASSWORD is not set")
        sys.exit(0)
    main()
