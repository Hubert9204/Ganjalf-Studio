# Sincronizzazione con upstream

Registro dei controlli periodici sulle dipendenze upstream di Ganjalf Studio.
Ogni sezione tiene per esteso solo gli ultimi 3 controlli; quelli più vecchi sono riassunti in una riga.

## llama.cpp

Ganjalf non contiene il codice di llama.cpp: `studio/install_llama_prebuilt.py` scarica una
release `bNNNNN-mix-<hash>` di `unslothai/llama.cpp`, e il launcher sceglie quale con il valore
predefinito di `GANJALF_LLAMA_PIN` in `scripts/ganjalf-launch.sh`. Spiegazione completa in
`studio/GANJALF_UPDATES.md`, sezione "La versione di llama.cpp".

- **Ultima release esaminata:** `b13075-mix-55ce265` (9 dicembre 2026)
- **Pin attuale:** `b12966-mix-e49c75f` (4 dicembre 2026)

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
