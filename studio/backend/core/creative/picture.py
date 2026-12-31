# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: a picture asked for in a chat whose Images button is off.

The button is a small icon nobody is told about, and it is off in a new account. Who asked for a watercolour of a cake
was given one drawn in code, shape by shape, though this computer has a model that paints. Where a picture is asked for,
``generate_image`` is offered all the same: it still asks before it does anything, as always.
"""

from __future__ import annotations

import re

_PICTURE = re.compile(
    r"\b(disegn[oi]|disegnin[oi]|illustrazion[ei]|immagin[ei]|immaginett\w+|foto|fotografi[ae]|acquerell\w+|dipint[oi]|quadr[oi]|ritratt[oi]|copertin[ae]|"
    r"pictures?|images?|photos?|drawings?|illustrations?|paintings?|watercolou?rs?|portraits?|covers?|artwork|"
    r"im[aá]gen(?:es)?|imagens?|imagem|dibujos?|ilustraci[oó]n(?:es)?|acuarelas?|retratos?|desenhos?|ilustraç\w+|aquarelas?|"
    r"dessins?|aquarelles?|peintures?|bild(?:er|ern)?|zeichnung(?:en)?|gem[äa]lde|aquarell\w*|zdj[ęe]ci\w*|obraz\w*|rysun\w+|"
    r"tekening(?:en)?|afbeelding(?:en)?|obr[áa]z\w*|kresb\w+|imagin[ei]|desen\w*|k[ée]p(?:et|ek)?|rajz\w*|bilde?t?|tegning\w*|teckning\w*|"
    r"kuva\w*|piirros\w*|εικόνα\w*|ζωγραφι\w*|resim\w*|çizim\w*|gambar\w*|lukisan\w*|hình ảnh|bức tranh)\b|"
    r"картин|рисун|изображени|фото|малюн|зображенн|صورة|رسمة|لوحة|تصویر|نقاشی|תמונה|ציור|चित्र|तस्वीर|ภาพ|รูป|絵|イラスト|画像|图片|圖片|插画|插畫|画|그림|사진|이미지",
    re.I,
)
# A picture that is worked out or that exists already, and a program about pictures.
_ELSE = re.compile(
    r"\b(app|script|code|codice|c[óo]digo|python|javascript|typescript|html|css|svg|api|canvas|matplotlib|component\w*|"
    r"grafic[oi]|diagramm\w+|schem[ai]|charts?|graphs?|plots?|diagrams?|flowcharts?|blueprints?|disegno tecnico|disegni tecnici|technical drawings?|cad|"
    r"step|stl|(?:stampa\w*|print\w*) (?:in )?3d|quotat[oi]|"
    r"descriv\w+|describe|analizz\w+|analy[sz]e|legg[ei]|read|allegat\w+|attached|this (?:image|picture|photo)|quest[ao] (?:immagine|foto|disegno)|"
    r"ridimension\w+|resize|ritagli\w+|crop|compress\w+|convert\w*|docker)\b|```",
    re.I,
)


def wanted(text: str) -> bool:
    """Whether the user is asking for a picture to be painted."""
    from . import song, start

    text = text[-4000:]
    return bool(
        _PICTURE.search(text)
        and song.MAKE.search(text)
        and not _ELSE.search(text)
        and not start.wanted(text)
    )
