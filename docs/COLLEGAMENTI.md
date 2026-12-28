# Collegamenti fra le suite

Che cosa passa già da una parte all'altra di Ganjalf, letto nel codice il 28 dicembre 2026 (G1). Serve a non costruire due volte la stessa cosa: prima di aggiungere un collegamento si guarda qui.

«Test» vuol dire che un test automatico lo percorre davvero; «dal vivo» che è stato visto con un modello vero.

## Che cosa hanno in comune

| Pezzo | Chi lo usa | Dove | Prova |
|---|---|---|---|
| Cartella del progetto | tutte: ogni strumento legge e scrive lì, e un file fatto da uno è visto dagli altri | `core/inference/tools.py` (`_get_workdir`) | dal vivo: conto, pezzo 3D e relazione nella stessa cartella |
| Elenco degli strumenti della chat | Engineering, Creative, CAD, giochi, documenti, browser: compaiono quando la conversazione ne parla o la cartella contiene già file di quel tipo | `routes/inference_parts/chat_completions.py` | test, dal vivo |
| Ricerca di una capacità con parole comuni (`engineering`) | Engineering Studio | `core/engineering/catalogue.py` | test, dal vivo |
| Programmi esterni: installazione, impronte, licenze | FFmpeg, FilmCraft, CAD, motore 3D, PlatformIO: un registro solo e una pagina sola | `core/creative/apps/registry.py` | test, dal vivo |
| Sandbox dei programmi | tutte | `core/inference/os_sandbox.py`, `core/creative/apps/launch.py` | test |
| Coda della scheda grafica | chat, immagini, video, voce, export | `core/inference/gpu_coordinator.py` | test, dal vivo |
| Piani con specialisti e revisore | chat, Creative Studio, giochi; Engineering dal 28 dicembre | `core/plugins/supervisor.py` | test |
| Storia dei file e «torna indietro» | chat e agenti, per i file di testo | `core/inference/file_history.py` | test |
| Modifiche fatte a mano, da non sovrascrivere | progetti creativi: ogni strumento che scrive, compresi quelli di ingegneria, si accorge se l'utente ha cambiato un file | `core/creative/changes.py` | test |
| Memoria del progetto | tutte le chat del progetto, qualunque strumento usino | `core/inference/project_memory.py` | test, dal vivo |
| Fonti e pagine citate | chat e agenti; i conti e le simulazioni non citano ancora la pagina da cui viene un dato | `core/rag` | test, dal vivo |

## Percorsi completi già visti

| Percorso | Stato |
|---|---|
| Conto della mensola, modello 3D controllato, relazione Word | dal vivo tre volte, una frase sola (G2) |
| Dispensa, formula, calcolo con le unità | dal vivo |
| Filtro, simulazione con tolleranze, grafico | dal vivo |
| Firmware compilato, schema dei collegamenti a parole | dal vivo |
| Storyboard, immagini, voce, montaggio, certificato | dal vivo in Creative Studio (G4 in parte) |

## Che cosa mancava, e ora c'è

Un agente incaricato di un passo di un piano aveva solo terminale, Python e file: un filtro lo dimensionava con conti suoi, senza unità né controlli. Ora riceve il calcolo, i simulatori, il firmware e il CAD quando il suo compito ne parla. Il revisore riceve solo il calcolo, che non scrive niente, per rifare un numero invece di crederci. Provato con test automatici e dal vivo il 28 dicembre su localhost: due agenti hanno simulato un filtro (997,6 Hz, in teoria 1.000) e calcolato un partitore; il revisore ha rifatto i conti e trovato due resistenze più adatte. Circa dieci minuti.

## Che cosa manca ancora

1. Il materiale di un conto o di una simulazione (grafici, valori) non entra da solo in un film o in una presentazione: va indicato il file (G3).
2. Un valore preso da una dispensa arriva nel calcolo senza la pagina da cui viene (C5, E5).
3. La revisione di un lavoro di ingegneria non controlla le unità in un documento Word: legge il testo (E6).
4. Le prove nel browser di una pagina fatta da Ganjalf non finiscono nella sua documentazione (G5).
