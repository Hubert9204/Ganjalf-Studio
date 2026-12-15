# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf Creative Studio: a creative project on disk, that people, agents and creative apps share.

* schema.py: ``creative.json``, versioned, with its validation and migrations.
* layout.py: the folders of a creative project, made without ever overwriting a file.
* assets.py: the user's originals in ``assets/source``, copied in and indexed with their SHA-256.
* protect.py: which folders are the originals, so that no agent or app writes there: the agents' own
  file tools refuse them, and every sandbox mounts them read-only (``core/inference/os_sandbox.py``).
* otio.py: the timeline as OpenTimelineIO JSON, and the conversion from a ``media.json``.
* changes.py: what changed in the project since Ganjalf last wrote there: the user's own edits,
  which agents are told about and must not overwrite.

The project is always a folder a person can open and edit by hand: every file here is plain JSON or the
media itself.
"""
