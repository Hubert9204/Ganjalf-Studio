# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: films and sound made from files in the project, with FFmpeg on this machine.

* project.py: the media project, one JSON file that people, chats and agents share: the clips in their
  order, sound under them, the size and the file that comes out. It becomes an FFmpeg command here, so
  that a model describes a cut instead of writing filter graphs.
* render.py: renders it, looks at what came out (does it decode to its end, is it as long and as large as
  the project says, is there picture and sound) and keeps every version that was exported.
* tools.py: ``edit_media`` and ``check_media``, offered only where FFmpeg is installed and the work is
  about media.

Another kind of work (animation, subtitles) is another builder beside project.py; the check of the result
and the versions are the same for all. Only what runs here is here.
"""
