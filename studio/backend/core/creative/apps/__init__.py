# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf Creative Studio: creative apps behind one contract, so that one can take another's place.

* contract.py: the capabilities (import and export a timeline, edit it, render a frame, export a film),
  their parameters and the one result every app gives.
* paths.py: every path an app is asked to touch, checked: inside the project, never in the originals,
  outside only in a folder the user granted to that app, read-only.
* commands.py: each app command classified by its id *and* its arguments (read, project write, export,
  destructive, outside the project); what is not classified is not run.
* install.py: an app Ganjalf downloads itself, pinned by version and SHA-256, kept outside the project.
* launch.py: every app process starts through the OS sandbox (core/inference/os_sandbox.py), never the
  plain MCP stdio path: the project the only writable folder, the app's folder read-only, the GPU only
  if the user granted it to that app (storage/creative_db.py, revocable, logged).
* registry.py: which apps are here, their version, their commands read from the app itself, and which
  capabilities they can serve, with the reason for each one they cannot.
* locks.py: one task at a time on an app project file; the next one waits its turn.
* filmcraft.py, ffmpeg.py: the adapters.
* service.py: picks the app, takes the lock, runs the capability: what the agents' tool calls.
"""
