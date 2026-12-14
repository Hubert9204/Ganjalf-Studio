# Aggiornamenti di Ganjalf Studio

Ganjalf è un fork che si installa da sorgente, quindi si aggiorna dal proprio repository GitHub. Il pacchetto `unsloth` su PyPI è Unsloth Studio ufficiale: installarlo sopra Ganjalf lo sostituirebbe, per questo nessun percorso di aggiornamento lo usa più senza una richiesta esplicita.

## Come si aggiorna

| Installazione | Comando | Da dove |
|---|---|---|
| Launcher (`scripts/ganjalf-launch.sh`) | `git pull && bash scripts/ganjalf-launch.sh` | il remote del tuo clone |
| Docker | `docker exec <container> unsloth-studio-update` | `UNSLOTH_STUDIO_REPO` @ `GANJALF_UPDATE_BRANCH` (predefiniti: questo fork, `main`) |
| CLI `unsloth studio update` | fa `git pull --ff-only` dal repository Ganjalf e reinstalla da sorgente | come sopra |

- `unsloth-studio-update --ref <ref>` installa un ref preciso dello stesso repository; `--pypi` installa la release di Unsloth da PyPI (sostituisce Ganjalf).
- Se il clone ha modifiche o commit locali, `unsloth studio update` non installa nulla e chiede di fare il merge a mano.

## L'avviso nell'interfaccia

Il backend confronta il commit da cui è stata costruita l'installazione con il branch seguito, tramite l'API GitHub `compare` (al massimo una richiesta ogni 6 ore, un'ora dopo un errore). Se il branch ha commit nuovi, il banner mostra quanti sono, il comando da copiare e un link alla pagina delle modifiche su GitHub.

Il commit locale viene da `GANJALF_STUDIO_REVISION`, poi dal file `.ganjalf-revision` (scritto dalla build Docker e da `unsloth-studio-update`, perché l'immagine non ha `.git`), poi da `git rev-parse HEAD`.

| Variabile | Effetto |
|---|---|
| `GANJALF_UPDATE_SOURCE=ganjalf` | predefinito: controlla il repository Ganjalf |
| `GANJALF_UPDATE_SOURCE=unsloth` | torna al comportamento di Unsloth (controllo su PyPI, `unsloth studio update` da PyPI) |
| `GANJALF_UPDATE_SOURCE=off` | nessun controllo (anche `UNSLOTH_DISABLE_UPDATE_CHECK=1`) |
| `GANJALF_UPDATE_REPO` | `owner/nome` o URL GitHub (predefinito: `UNSLOTH_STUDIO_REPO`, poi `Hubert9204/Ganjalf-Studio`) |
| `GANJALF_UPDATE_BRANCH` | branch da seguire (predefinito `main`) |
| `GITHUB_TOKEN` | facoltativo, alza il limite di richieste all'API GitHub |

L'app desktop (Tauri), se la compili, cerca gli aggiornamenti tra le release di questo fork e non tra quelle di Unsloth. Le release devono essere firmate con la chiave indicata in `studio/src-tauri/tauri.conf.json`: finché il fork non ne pubblica, l'app non trova aggiornamenti.

Restano verso Unsloth solo cose che non installano Ganjalf: i binari precompilati di llama.cpp, audio.cpp e whisper.cpp, il pacchetto `unsloth-zoo`, le note di rilascio e la documentazione di Unsloth. Per llama.cpp la versione la decide Ganjalf (sezione sotto).

## La versione di llama.cpp

Il fork non contiene codice di llama.cpp: l'installer (`studio/install_llama_prebuilt.py`) scarica un binario già compilato dalle release di [`unslothai/llama.cpp`](https://github.com/unslothai/llama.cpp/releases), e lo salva in `~/.ganjalf-studio/llama.cpp` con un file `UNSLOTH_PREBUILT_INFO.json` che registra il `release_tag` installato.

Il launcher imposta `UNSLOTH_LLAMA_KEEP_PREBUILT=1`, quindi una reinstallazione non cambia il llama.cpp già presente. Da solo questo lo lascerebbe fermo per sempre: un modello con una nuova architettura o un nuovo pre-tokenizer non si caricherebbe (è successo con Qwen4: `unknown pre-tokenizer type: 'qwen4'`). Per questo il launcher **fissa anche la release da installare**:

- il valore predefinito è in `scripts/ganjalf-launch.sh` (`GANJALF_LLAMA_RELEASE_TAG`); oggi è `b13171-mix-fb9792b`, cioè upstream b13171 (che contiene già `model: qwen4`, [ggml-org/llama.cpp#33626](https://github.com/ggml-org/llama.cpp/pull/33626), arrivata upstream in b12969) più le ottimizzazioni CUDA e MoE di Unsloth;
- il tag fa parte del marker di installazione: cambiandolo, al lancio successivo parte una sola reinstallazione, che sostituisce un llama.cpp con `release_tag` diverso e mantiene quello che coincide;
- a ogni avvio il launcher stampa quale build è installata e avvisa se non coincide con il pin (per esempio se il download è fallito: in quel caso l'installer tiene la build precedente).

| Variabile | Effetto |
|---|---|
| `GANJALF_LLAMA_RELEASE_TAG=<tag>` | usa quella release pubblicata, anche più vecchia (rollback: `b12966-mix-e49c75f`) |
| `GANJALF_LLAMA_RELEASE_TAG=` (vuota) | nessun pin: resta la build installata, come prima |
| `UNSLOTH_LLAMA_RELEASE_TAG=<tag>` | se già impostata, ha la precedenza sul valore del launcher |

**Per passare a una build più recente** (per esempio per un nuovo modello): scegli il tag in [releases](https://github.com/unslothai/llama.cpp/releases), cambia il valore predefinito nel launcher e fai `git pull && bash scripts/ganjalf-launch.sh`. Prima di cambiarlo verifica che la release contenga la PR che ti serve, leggendone le note.

La reinstallazione per il cambio di tag riesegue `install.sh --local` per intero (frontend e dipendenze compresi), non solo il download di llama.cpp. Se Studio è in esecuzione l'installer di llama.cpp si rifiuta di sostituire i binari: chiudilo prima.

Il launcher cerca la build installata in `~/.ganjalf-studio/llama.cpp` e poi in `~/.unsloth/llama.cpp`. Se `GANJALF_HOME` è diverso, vale la cartella `llama.cpp` dentro `GANJALF_HOME`.

## La cache degli esperti MoE in VRAM

Quando gli esperti di un modello MoE non stanno tutti in VRAM, Studio può aggiungere `--moe-cache-mib auto`: gli esperti restano in RAM e quelli più usati vengono tenuti in una cache sulla GPU. Per **Qwen4** la cache si attiva ogni volta che gli esperti finiscono in RAM, come in Unsloth. Per gli altri MoE resta la regola precedente: solo se la GPU terrebbe comunque il 35-75% degli esperti.

Servono una sola GPU dedicata CUDA o ROCm, la memoria GPU su Auto (niente layer manuali, `-ot` o `--n-cpu-moe`) e RAM libera sufficiente per gli esperti. Il modello viene riconosciuto dal nome: se hai rinominato il file GGUF togliendo "Qwen4", usa `UNSLOTH_MOE_CACHE=on`.

| Variabile | Effetto |
|---|---|
| `UNSLOTH_MOE_CACHE=off` | nessuna cache, come prima per Qwen4 su 8 GB |
| `UNSLOTH_MOE_CACHE=on` | cache per ogni MoE con esperti in RAM, senza guardare la quota |
| `LLAMA_ARG_MOE_CACHE_CPU_SHARE=<0-1>` | opzione di llama.cpp: quota dei miss calcolata dalla CPU invece che caricata sulla GPU (predefinito 0). Da misurare, può aiutare con una cache piccola o un PCIe lento |

Il log del server (`~/.ganjalf-studio/logs/server`) dice a ogni caricamento se la cache è attiva, o perché non lo è (righe `MoE cache` e `MoE experts`).

## Allineamento con Unsloth

```bash
git remote add upstream https://github.com/unslothai/unsloth   # una volta
git fetch upstream main
git merge upstream/main
```

Prima del merge controlla i file in conflitto. Dopo, verifica che le modifiche di Ganjalf siano ancora al loro posto: rebranding (`translate()` in `i18n/messages.ts` e le stringhe dell'interfaccia), protocollo agentico (`core/inference/agentic_protocol.py`), skill e prompt, offload automatico, aggiornamenti (`utils/ganjalf_update.py`, `docker/unsloth_studio_update.sh`), pin di llama.cpp (`scripts/ganjalf-launch.sh`). I test che lo controllano hanno nomi che iniziano con `test_ganjalf_` o `ganjalf-`.
