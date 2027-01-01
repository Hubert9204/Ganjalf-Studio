# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: a song asked for in an ordinary chat.

Music was made in Creative Studio and on the Audio page only. Who asked any other chat for a birthday song was given
its words, with nothing said about the music. Here such a request is given ``generate_music``: the music model of
Creative Studio, in the same queue for the graphics card and with the same question before the chat's model is set
aside. Where it cannot work, the tool says why and where to go, so that the answer can.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import tempfile
import unicodedata
from typing import Any, Optional

logger = logging.getLogger(__name__)

NAME = "generate_music"
MOST_SECONDS = 240
USUAL_SECONDS = 60
# Below this, in parts of full scale, nobody hears anything.
SILENT = 0.005

_SONG = re.compile(
    r"\b(canzon\w+|ninna ?nann[ae]|jingles?|musich\w+|music[ah]?|motivett\w+|melodi\w+|colonn[ae] sonor[ae]|bran[oi] musical\w+|"
    r"songs?|lullab(?:y|ies)|tunes?|melod(?:y|ies)|anthems?|soundtracks?|music|"
    r"canci[oó]n(?:es)?|nanas?|m[uú]sicas?|chansons?|berceuses?|musiques?|lied(?:er)?|wiegenlied|musik|melodie|"
    r"can[cç](?:ão|ões|ao|oes)|liedjes?|muziek\w*|piosenk\w+|kołysank\w+|muzyk\w+|p[ií]sni?[čcěe]?\w*|hudb\w+|c[âa]ntec\w*|muzic\w+|"
    r"dal(?:t|ok|ocsk\w+)|zen[eé]\w*|l[åa]t(?:en|ar)?|sång\w*|sang\w*|musikk\w*|laulu\w*|musiikki\w*|τραγο[υύ]δι\w*|μουσικ\w+|"
    r"şark[ıi]\w*|m[üu]zi[kğ]\w*|lagu|bài hát|nhạc)\b|песн|песен|мелоди|музык|пісн|музик|أغنية|اغنية|موسيقى|ترانه|آهنگ|موسیقی|"
    r"שיר|מנגינה|מוזיקה|गाना|गीत|संगीत|เพลง|ดนตรี|歌|曲|音楽|音乐|音樂|노래|음악|멜로디",
    re.I,
)
MAKE = re.compile(
    r"\b(fammi|farmi|fai|facci|fate|fare|crea\w*|compon\w+|comporr\w+|scriv\w+|invent\w+|gener\w+|produ\w+|prepar\w+|vorrei|voglio|"
    r"mi serve|ci serve|cant\w+|disegna\w*|dipingi\w*|make|draw|paint|create|compose|write|generate|produce|sing|need|want|"
    r"haz\w*|hacer|comp[oó]n\w*|escrib\w+|quiero|necesito|fais|faire|cr[ée]\w+|[ée]cri\w+|veux|voudrais|"
    r"mach\w*|schreib\w*|erstell\w*|komponier\w*|brauch\w*|möchte|faz\w*|faça\w*|cri[ae]\w*|escrev\w+|quero|preciso|"
    r"maak|schrijf|componeer|zr[óo]b\w*|stw[óo]rz\w*|napisz\w*|skomponuj\w*|ud[ěe]lej\w*|vytvo[řr]\w*|napi[šs]\w*|"
    r"f[ăa]\w*|creeaz[ăa]|scrie|compune|csin[áa]lj\w*|[íi]rj\w*|g[öo]r|skriv\w*|lav|lag|tee|tehdä|kirjoita|sävellä|"
    r"φτιάξε|γράψε|yap\w*|yaz\w*|bestele\w*|buat\w*|tulis\w*|làm|viết|sáng tác)\b|"
    r"сдела|напиш|созда|сочин|хочу|зроб|створ|اصنع|اكتب|ألّف|أنشئ|اعمل|بساز|بنویس|תעש|תכתוב|תיצור|बना|लिख|แต่ง|ทำ|สร้าง|"
    r"作って|書いて|作曲|写|創作|创作|生成|做|만들|작곡|써",
    re.I,
)
# About music without any to be made: a program, a list to listen to, what one already is, the words by themselves.
_ELSE = re.compile(
    r"\b(app|script|code|codice|c[óo]digo|python|javascript|typescript|html|css|api|player|plugin|playlists?|spotify|"
    r"accord[oi]|chords?|spartit\w+|sheet music|midi|musicxml|"
    r"database|download\w*|scaric\w+|trascri\w+|transcri\w+|convert\w*|programm\w*|software|"
    r"solo (?:il testo|le parole)|(?:il )?testo (?:di|della|per) (?:una|la) canzon\w+|lyrics only|only (?:the )?lyrics|just (?:the )?(?:lyrics|words))\b|```",
    re.I,
)

TOOL: dict = {
    "type": "function",
    "function": {
        "name": NAME,
        "description": (
            "Make a real piece of music, sung or instrumental, with the music model on this computer, and put the audio "
            "file in the chat. When the user asks for a song, a lullaby, a jingle or a tune, this is what they mean: do "
            "not answer with the words alone, and do not compute sounds in code. Write the lyrics yourself first, in the "
            "user's language, short lines that rhyme and can be sung, and give them here. It takes a few minutes and "
            "asks the user first. Call it once; again only if the user wants another take."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "description": "How it sounds, in English: genre, mood, tempo, instruments, kind of voice and the language it is sung in",
                },
                "lyrics": {
                    "type": "string",
                    "description": "The words, with [verse] and [chorus] on lines of their own. Leave out for an instrumental",
                },
                "seconds": {
                    "type": "number",
                    "description": f"Length, 10 to {MOST_SECONDS}. About 4 seconds for each line that is sung; {USUAL_SECONDS} if not given",
                },
                "title": {
                    "type": "string",
                    "description": "A short title, for the name of the file",
                },
                "seed": {
                    "type": "integer",
                    "description": "Another number gives another take (optional)",
                },
            },
            "required": ["prompt"],
        },
    },
}

_WHERE = "the Audio page of Ganjalf, Music, makes songs too"


def wanted(text: str) -> bool:
    """Whether the user is asking for music to be made."""
    from . import start

    text = text[-4000:]
    return bool(
        _SONG.search(text)
        and MAKE.search(text)
        and not _ELSE.search(text)
        and not start.wanted(text)
    )


def why_not() -> str:
    """Why a song asked now is refused whatever the user answers; "" when it may work."""
    from core.creative.generation import runners, service
    from core.inference import chat_media_swap
    from utils.account_context import current_account

    if not any(runners.audio_model_downloaded(model) for model in service.MUSIC_MODELS):
        return (
            "Error: there is no music model on this computer. Tell the user that the song needs one: whoever hosts "
            "Ganjalf downloads ACE-Step 1.5 (audio.cpp) from the model picker, and then the same request works. You can "
            "give the words meanwhile, saying that they are only the words."
        )
    if not chat_media_swap.other_loader()[0]:
        return (
            "Error: the chat model was loaded by another account, so this chat cannot set it aside to make music. Do not "
            f"call this tool again. Tell the user that {_WHERE}, and waits for the graphics card by itself; give the words "
            "and the style to put there."
        )
    if not chat_media_swap._credential_can_swap(current_account()):
        return f"Error: this access may not change the loaded model. Tell the user that {_WHERE}."
    return ""


def _name(title: Any, workdir: str, ending: str) -> str:
    plain = unicodedata.normalize("NFKC", str(title or "")).strip().lower()
    plain = re.sub(r"[^\w]+", "-", plain).strip("-_")[:50].strip("-_") or "song"
    name, n = f"{plain}.{ending}", 2
    while os.path.lexists(os.path.join(workdir, name)):
        name, n = f"{plain}-{n}.{ending}", n + 1
    return name


def _loudest(path: str) -> Optional[float]:
    """The highest sample, in parts of full scale; None for a file that cannot be told."""
    import wave

    import numpy as np

    try:
        with wave.open(path, "rb") as audio:
            if audio.getsampwidth() != 2:
                return None
            top = 0
            while frames := audio.readframes(1 << 18):
                top = max(
                    top, int(np.abs(np.frombuffer(frames, dtype = "<i2").astype(np.int32)).max())
                )
    except (OSError, EOFError, wave.Error, ValueError):
        return None
    return top / 32768


def _as_mp3(source: str, target: str) -> bool:
    """What a phone and a message take. Without FFmpeg the song stays a WAV."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return False
    try:
        done = subprocess.run(
            [ffmpeg, "-v", "error", "-nostdin", "-y", "-i", source, "-vn", "-b:a", "192k", target],
            stdin = subprocess.DEVNULL,
            capture_output = True,
            timeout = 120,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return done.returncode == 0 and os.path.isfile(target) and os.path.getsize(target) > 0


def _params(arguments: dict) -> dict:
    lyrics = str(arguments.get("lyrics") or "").strip()
    try:
        seconds = float(arguments.get("seconds") or USUAL_SECONDS)
    except (TypeError, ValueError):
        seconds = USUAL_SECONDS
    params: dict = {
        "prompt": str(arguments.get("prompt") or "").strip(),
        "duration_seconds": min(MOST_SECONDS, max(10.0, seconds)),
        "instrumental": not lyrics,
    }
    if lyrics:
        params["lyrics"] = lyrics
    if isinstance(arguments.get("seed"), int) and not isinstance(arguments["seed"], bool):
        params["seed"] = abs(arguments["seed"]) % (2**31 - 1)
    return params


def run(
    arguments: Any,
    *,
    workdir: str,
    cancel_event = None,
    approved: bool = False,
    tell = None,
) -> str:
    """Make one piece into ``workdir``; always the text of a result, ``Error: ...`` when there is none."""
    from core.creative.generation import runners, service
    from utils.account_context import current_account

    arguments = arguments if isinstance(arguments, dict) else {}
    if not str(arguments.get("prompt") or "").strip():
        return "Error: generate_music needs a prompt: genre, mood, tempo, instruments and voice."
    if refused := why_not():
        return refused
    if not approved:
        return (
            "Error: making music sets the chat's model aside, and the user has not agreed to it. Do not try again unless "
            "they ask for it."
        )
    account = current_account()
    try:
        params = service.clean_params("music", _params(arguments))
    except service.GenerationError as exc:
        return f"Error: {exc}"
    model = service._default_model("music", params)
    os.makedirs(workdir, exist_ok = True)
    with tempfile.TemporaryDirectory(prefix = "ganjalf-song-") as scratch:
        ctx = runners.Context(
            subject = getattr(account, "username", None) or "unsloth",
            scratch = scratch,
            in_turn = True,
            tell = tell,
        )
        try:
            made, _timing = service._run_local(
                "music",
                params,
                model,
                label = "a song for a chat",
                project_id = None,
                account = account,
                ctx = ctx,
                cancel = cancel_event,
                in_turn = True,
            )
        except runners.RunnerError as exc:
            return f"Error: the song was not made: {exc}. Tell the user so; {_WHERE}."
        except Exception as exc:  # noqa: BLE001 - a tool result, never a crashed turn
            logger.warning("generate_music failed: %s", exc, exc_info = True)
            return f"Error: the song was not made: {exc}"
        loudest = _loudest(made.path)
        if loudest is not None and loudest < SILENT:
            return (
                "Error: what the music model gave is silent, so nothing was handed over. Try once more with another "
                "seed and a plainer prompt, or tell the user that it did not work."
            )
        name = _name(arguments.get("title"), workdir, "mp3")
        if not _as_mp3(made.path, os.path.join(workdir, name)):
            name = _name(arguments.get("title"), workdir, made.ext)
            shutil.copyfile(made.path, os.path.join(workdir, name))
    seconds = round(float(made.meta.get("seconds") or params["duration_seconds"]))
    said = [
        f'Made "{name}": {seconds} seconds, {"instrumental" if params["instrumental"] else "sung"}'
        + (f", seed {made.meta['seed']}" if made.meta.get("seed") is not None else "")
        + ". The user can play it right under the answer.",
        "Nobody has listened to it yet, and you cannot: do not say how it sounds. Say that some words may come out badly "
        "sung, and offer another take. Give the lyrics in the answer.",
        *(note[:1].upper() + note[1:].rstrip(".") + "." for note in ctx.notes),
    ]
    return " ".join(said)
