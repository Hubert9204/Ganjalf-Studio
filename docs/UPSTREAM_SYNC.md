# Sincronizzazione con upstream

Registro dei controlli periodici sulle dipendenze upstream di Ganjalf Studio.
Ogni sezione tiene per esteso solo gli ultimi 3 controlli; quelli più vecchi sono riassunti in una riga.

## llama.cpp

Ganjalf non contiene il codice di llama.cpp: `studio/install_llama_prebuilt.py` scarica una
release `bNNNNN-mix-<hash>` di `unslothai/llama.cpp`. Il launcher può scegliere un tag esplicito,
ma per default usa la selezione compatibile dell’installer. Spiegazione completa in
`studio/GANJALF_UPDATES.md`, sezione "La versione di llama.cpp".

- **Ultima release esaminata:** `b13171-mix-fb9792b` (12-13 dicembre 2026)
- **Pin attuale:** nessuno per default (dal 19 dicembre 2026; precedente: `b13171-mix-fb9792b`; rollback: `GANJALF_LLAMA_RELEASE_TAG=b12966-mix-e49c75f`). Il controllo aggiornamenti di llama.cpp è di nuovo attivo; non è stata verificata una nuova specifica release su GPU.

### Controllo del 15 dicembre 2026

**Decisione: pin aggiornato da `b12966-mix-e49c75f` a `b13171-mix-fb9792b`, su richiesta dell'utente.**

Controllo fatto in chat con git anonimo (tag e commit): l'API GitHub e le pagine delle release
di `unslothai/llama.cpp` e `ggml-org/llama.cpp` non sono raggiungibili dalle sessioni. Asset,
manifest e issue **non sono stati verificati da qui**: il controllo dei binari spetta all'utente.

**Verifica degli asset (15/12, pomeriggio):** scaricati direttamente dalla release (gli URL di
download funzionano dalla sessione, l'API no).
- Il manifest elenca gli stessi 39 pacchetti di `b12966-mix-e49c75f`, per le stesse piattaforme;
  `llama-prebuilt-sha256.json` ha 42 voci come prima.
- Sha256 controllati: `linux-x64-cpu`, `linux-x64-cuda12-newer`, `linux-x64-cuda13-newer`, tutti
  uguali a quelli del file dei checksum. I pacchetti CUDA 12/13 `newer`, `older` e `portable`
  coprono sm_89 (RTX 4060).
- `llama-server --version` del pacchetto CPU: `build 13171, commit d967bd480`. `libllama` contiene
  l'architettura `qwen4`, sia nel pacchetto CPU sia in quello CUDA 13.
- Non provato qui: l'avvio sulla GPU, che si vede solo sul PC dell'utente.

- Tra i due tag: 205 commit upstream (b12966..b13171) e 115 patch Unsloth in più nel `pr-set`
  (da 49 a 146). Nessuna patch del pin manca nella candidata: l'unica tolta è `model: qwen4`
  (ggml-org #33626), ora parte di upstream. Le correzioni della regressione Windows CUDA 12
  (b13042) sono incluse.
- Utile per l'uso dell'utente:
  - MoE con esperti in RAM: cache degli esperti cercata e riempita nel grafo (#33963), letture
    direct I/O a pipeline (#33698), esperti pinned con la cache attiva (#33612), prefetch dei pesi
    in RAM nelle patch Unsloth; tolta una patch che bloccava il sistema con poca RAM libera;
  - MTP e speculativa: correzioni MTP di qwen4exp (#33778, #33702), riduzione del vocabolario
    della bozza per l'MTP dei Qwen 3.5/3.6 (#29143), patch Unsloth che tiene la testa MTP su una
    GPU quasi piena e drafter DFlash2 per Qwen4-35B-A3B;
  - KV `q8_0`: flash attention sparsa in decodifica su CUDA (#33682);
  - tool calling e template: correzioni jinja (#33880, #33820, #33884), parser qwen3-coder
    (#33772, #33701), marcatore dei media nei template (#33933);
  - slot e stabilità: prompt ripulito negli slot interrotti (#33777), stop durante il
    caricamento (#33901), overflow nella detokenizzazione (#33802), fusione CUDA (#34163).
- Rischi: 13 patch Unsloth dell'ultimo giro sono segnate come non ancora verificate (con
  interruttore); il pinning degli esperti in RAM con Nemotron 120B su 64 GB va provato.
  Se il download della release fallisse, l'installer tiene la build precedente.

Verifica: `bash -n scripts/ganjalf-launch.sh` OK; `tests/test_ganjalf_*.py`,
`test_kernel_install.py` e `test_mxc_runtime_integrity.py`: 852 passati, 5 saltati.
Velocità e caricamento dei modelli da provare sul PC dell'utente.

### Controllo del 14 dicembre 2026

**Decisione: pin invariato (`b12966-mix-e49c75f`).**

Release esaminate (dalle pagine pubbliche e dalle issue: l'API GitHub di `unslothai/llama.cpp`
e `ggml-org/llama.cpp` non era abilitata per il controllo automatico):

- `b13019-mix-d3b4684` e `b13029-mix-3d14997`: **regressione su Windows con CUDA 12.** Il backend
  CUDA chiamava una funzione presente solo nel runtime CUDA 12.8 o successivo. Con un runtime più
  vecchio sul PATH, la GPU risultava "rilevata ma non utilizzabile" e il modello girava sulla CPU
  (unslothai/unsloth#21945, #21790; segnalato anche con Qwen4-35B-A3B).
  `b12966-mix` non ha il problema.
- `b13042` upstream: corregge quella regressione (le build CUDA 12 cercano la funzione a runtime).
  Con la cache MoE attiva, gli esperti in RAM vengono anche bloccati in memoria (pinned) (ggml-org #33612).
- `b13075-mix-55ce265` (9 dicembre, la più recente trovata): contiene la correzione e mantiene
  qwen4exp/Qwen4, Qwen MTP, `--moe-cache-mib auto` e `--cache-ram auto`. Ha inoltre:
  - un'operazione CUDA fusa per qwen4exp (ggml-org #33707);
  - flash attention sparsa con KV cache `q8_0` (circa −50% di memoria, ggml-org #33682);
  - `tool_choice` con tool nominato e `response_format` (ggml-org #33931);
  - una correzione del marcatore dei media nei template (ggml-org #33933).

Perché non si aggiorna ancora:

1. **Asset non verificati.** L'installer sceglie i file dal manifest della release. Senza API
   non è stato possibile leggere né il manifest né i nomi degli asset di `b13075`: la pagina ne
   indica 45, come `b12966`, ma senza i nomi. Proprio in `b13029` l'asset Windows CUDA 12
   compariva come `windows-x64-cuda12-older`, mentre il pin usa `cuda12-portable`.
2. **Release successive al 9 dicembre non visibili.** Non si sa se esista una build più nuova o
   se `b13075` abbia regressioni segnalate dopo l'uscita.
3. **Issue ancora aperte.** unslothai/unsloth#21790 (GPU non usata dopo l'aggiornamento) risultava
   ancora aperta, mentre #21945, segnalata dal manutentore come duplicato, è stata chiusa il 14 dicembre.
   unslothai/unsloth#21835 segnala un rallentamento di Qwen3.8 27B. La issue upstream collegata
   (ggml-org #33883) riguarda AMD ROCm/Vulkan, non CUDA, e non è confermata.
4. **Da provare sul PC dell'utente.** Il pinning degli esperti in RAM (ggml-org #33612) cambia
   l'uso della memoria con `--moe-cache-mib auto`. Su 64 GB con Nemotron 120B va provato prima.

Candidata per il prossimo controllo: `b13075-mix-55ce265` o successiva, quando si potranno
verificare gli asset (Linux x86_64 CUDA, Windows x86_64, macOS arm64) e lo stato delle issue.

Proposta, senza codice: nessuna opzione nuova di llama-server richiede cambi in
`core/inference/llama_cpp.py`. Dopo l'aggiornamento conviene controllare due cose:
- che la riga di log `moe cache auto: all routed experts in host RAM, cache N MiB`, letta da
  `_FIT_MOE_CACHE_RE`, sia ancora uguale;
- se la KV cache `q8_0` vada proposta come predefinita per Qwen4 con 8 GB di VRAM.

Verifica: `bash -n scripts/ganjalf-launch.sh` OK. `tests/test_ganjalf_*.py`: 706 passati,
3 saltati e 1 fallito solo in esecuzione parallela
(`test_a_command_is_stopped_before_the_machine_runs_out_of_memory`, passa da solo; succede
già su `main` senza modifiche).

### Controlli precedenti

- 8 dicembre 2026: pin portato a `b12966-mix-e49c75f` per il supporto Qwen4 (commit 39c01f8e5; nessun registro precedente).
