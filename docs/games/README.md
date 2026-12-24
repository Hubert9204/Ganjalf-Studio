# Giochi in Ganjalf Studio

Ganjalf crea giochi 3D veri con lo strumento `game_studio` (`studio/backend/core/games/`), invece di uno
script Python senza asset.

## Scelte tecniche

| Compito | Scelta | Motivo |
| --- | --- | --- |
| Motore | Godot 4.8 (MIT) | Libero, leggero, esporta per Linux e Windows, comandabile da riga di comando |
| Terreno | Terrain3D 1.1 (MIT) | Mondi di chilometri con dettaglio a distanza |
| Modelli | Blender 5.3 come libreria Python, più un kit nostro | ArtCraft lavora in 2D, video e audio: non modella mappe o personaggi |
| Personaggi | KayKit (CC0), 9 personaggi con 76 animazioni | Un modello linguistico non scolpisce bene un volto alla cieca |
| Persone realistiche | Corpo di MakeHuman (CC0), vestiti e armi del kit, stesse 76 animazioni | Pacchetto facoltativo: 16 persone con proporzioni vere |
| Fantascienza realistica | Demo di Godot (CC BY 3.0) | Pacchetto facoltativo: robot, camion, container, superfici in metallo |
| Superfici | 26 materiali in rilievo generati dal kit | Usabili anche nei modelli che l'agente costruisce da sé |
| Texture | Generate dal kit, oppure Poly Haven (CC0) | Nessun download obbligatorio |
| Interfaccia, icone, musica | Suite ArtCraft, nei progetti Creative Studio | È il suo mestiere |

## Come funziona

1. `new` copia un gioco completo e giocabile (`template/open_world`) o un progetto vuoto (`template/blank`).
2. L'agente riscrive `world.json` (la terra) e `game.json` (personaggi, creature, oggetti, missioni) e
   aggiunge regole in `game/game.gd`.
3. `check` convalida i dati, costruisce il mondo (`toolkit/worldgen.py`), importa e **gioca** i passi
   chiesti, senza grafica: pochi secondi.
4. `look` fotografa luoghi e momenti; l'agente guarda le immagini e corregge.
5. `export` produce i programmi per Linux e Windows in `build/`, apre in una finestra quello per Linux e lo
   fotografa (`pictures/exported.png`). Quello per Windows non si può aprire qui.

## Stile

* `"style": "realistic"` in `world.json` dà superfici in rilievo a case, castelli, alberi e rocce, cambia luce e
  prati, e sostituisce i personaggi stilizzati con le persone realistiche, se il pacchetto è installato.
* Senza quella riga il mondo resta nello stile dipinto di prima.
* `find` con `show` fotografa i modelli trovati: l'agente li guarda prima di scegliere, e se non trova nulla di
  adatto ne costruisce uno con `model`.

## Animali e compagni

* Cani, cuccioli, gatti, lupi, volpi, orsi, cervi, cavalli, mucche, maiali e pecore hanno una pelle unica e
  liscia. `kit.quadruped` ne fa di nuovi, `kit.flesh` dà la stessa pelle a qualunque forma.
* `"companions": ["puppy"]` in `game.json`, o `Game.befriend("puppy")`, dà al giocatore un compagno che lo segue,
  avvisa quando un nemico è vicino, combatte, non può essere ferito e resta nei salvataggi.

## Armi da fuoco

`kit/gun.gd`: un oggetto con `"gun"` in `game.json` spara, si ricarica, ha mirino, munizioni, rinculo e colpi alla
testa, in prima e in terza persona. L'agente scrive solo i dati (guida `shooter`).

## Sicurezza

* Tutto gira nella sandbox del sistema, senza rete e senza scheda video: è scrivibile solo la cartella della
  chat. La grafica dei controlli è calcolata dal processore, così la scheda resta al modello.
* Ogni pezzo scaricato (Godot, Terrain3D, Blender, ambiente Python, modelli) è fissato a una versione e al suo
  hash. L'installazione parte solo dall'utente: Creative Studio, Applicazioni, «Giochi (Godot + Blender)» e, a
  parte, «Giochi: modelli realistici» (circa 280 MB da scaricare, 120 MB su disco).
* I file di Poly Haven arrivano solo dai suoi server, controllati con l'MD5 dell'API; il credito finisce in
  `CREDITS.md`.

## Limiti attuali

* Animali e mostri del kit restano stilizzati anche nei mondi realistici: pelle liscia, senza pelo.
* Il kit si installa solo su Linux x86_64 (i giochi esportati funzionano anche su Windows).
* I fotogrammi al secondo non sono misurabili nei controlli, perché non usano la scheda video.
