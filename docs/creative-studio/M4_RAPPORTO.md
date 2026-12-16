# Rapporto M4 — Coordinatore della GPU

Stato al 16/12/2026, pomeriggio. Commit:
- `bf0f0a8`: il coordinatore;
- `49ce23a`: correzione del ricaricamento di Qwen, trovata nella prova sul tuo PC;
- `40f8713`: correzioni per la CI (codifica del testo, traduzioni).

In questo rapporto un test conta solo se è stato eseguito davvero.

## Cosa è stato fatto

| Parte | File | Cosa fa |
| --- | --- | --- |
| Coda unica | `core/inference/gpu_coordinator.py` | Ogni lavoro sulla GPU prende una prenotazione. Dichiara il tipo (modello, render, generazione, encoder), la memoria prevista, la priorità e la durata attesa. I lavori partono in ordine di priorità; a parità, chi è arrivato prima. Nessuno passa davanti a chi aspetta prima di lui. Un lavoro avviato non viene mai interrotto, qualunque sia la priorità dell'altro |
| Spazio in memoria | stesso file | Un lavoro parte se il driver riporta abbastanza memoria libera. Il calcolo sottrae la memoria già promessa ai lavori in corso e un margine di 256 MiB. Se non basta, la coda scarica i modelli residenti fermi: prima immagini e video, poi la chat. Una chat che sta rispondendo viene aspettata, mai interrotta |
| Ritorno della chat | stesso file e `gpu_arbiter.py` | Quando la coda si svuota, la chat torna da sola, con il contesto salvato se è stata la coda a scaricarla. Lo stesso vale se a scaricarla è stato il caricamento di un modello dentro una prenotazione, per esempio una generazione che carica Wan |
| Misura | stesso file | La memoria la legge il driver con `nvidia-smi`: quella del processo e dei suoi figli, e quella totale della scheda. Le app esterne non la dichiarano. Senza una lettura, come su AMD o Mac, i lavori sulla GPU girano uno alla volta |
| Arbitro | `core/inference/gpu_arbiter.py` | Prima di caricare un modello si aspetta la fine dei render e degli encoder in corso, e durante il caricamento non ne parte nessuno. `evict_resident` permette alla coda di scaricare un solo modello. Senza lavori in coda tutto resta come prima di M4 |
| Generazioni | `routes/video.py`, `routes/inference_parts/media.py` | `/video/generate` e `/images/generate` prendono il loro turno e tengono la GPU fino alla fine del lavoro. Fanno eccezione i provider remoti, e una seconda generazione accanto alla prima, che risponde "occupato" come prima |
| FilmCraft | `core/creative/apps/filmcraft.py` | Riceve la GPU solo per gli export con l'encoder hardware, e solo se gliel'hai concessa. Quando la coda gliela assegna, usa la GPU. Se non c'è spazio, codifica sulla CPU e lo segnala con un avviso. Tutte le altre sessioni girano sulla CPU, quindi nulla usa la GPU fuori dalla coda |
| NVENC nella sandbox | `core/inference/sandbox_linux.py` | Con la GPU concessa, la sandbox monta in sola lettura le voci di `/sys` che il driver NVIDIA legge: dispositivi PCI, moduli `nvidia*`, `drm`, `dev/char`. Senza la GPU non monta nulla di `/sys` |
| Pagina Lavori | `routes/agent_work.py`, `machine-strip.tsx`, traduzioni | Mostra chi è sulla GPU e da quanto, chi è in coda e quale modello è stato scaricato per fare spazio. Gli altri account vedono che c'è un lavoro, non quale |

**FFmpeg.** Gli export di Ganjalf con FFmpeg oggi usano sempre la CPU, quindi non prendono prenotazioni. Il tipo "encoder" è già previsto nella coda per quando useranno l'encoder hardware.

## Prova sul tuo PC (RTX 4060, 8 GB)

Partenza: Qwen4-35B-A3B Q6_K_XL caricato, circa 7,2 GB occupati su 8188 MiB. Modello video: Wan2.1 T2V 1.3B in GGUF Q8_0. Il cambio automatico del modello media era acceso per la prova e la GPU era concessa a FilmCraft. Alla fine ho rimesso tutti e due com'erano.

**Prima esecuzione completa:**

| Tempo | Evento |
| --- | --- |
| 0 s | Qwen comincia una risposta lunga |
| 3,0 s | Chiedo la generazione video (832×480, 25 fotogrammi, 8 passi) |
| 3,3 s | Chiedo l'export di FilmCraft con NVENC |
| 3–18 s | Aspettano tutti e due. In coda l'export sta davanti alla generazione, anche se è arrivato dopo, perché ha priorità più alta |
| 18,2 s | Qwen finisce di rispondere |
| 19 s | La coda scarica Qwen e ne salva il contesto, in **0,55 s**. Parte l'export |
| 20,2 s | Export finito: **239 MiB** usati da FilmCraft nella sandbox |
| 21 s | Parte la generazione, che carica Wan |
| 42 s | Chiedo un secondo export mentre la generazione è in corso: **aspetta e non la interrompe** |
| 71 s | Generazione finita. Il secondo export parte dopo 29 s di attesa |
| 73 s | La ricarica di Qwen **fallisce**: "the server loop is not running". Corretto in `49ce23a` |

**Seconda esecuzione, dopo la correzione.** L'export questa volta ci stava accanto a Qwen: 739 MiB liberi.

| Tempo | Evento |
| --- | --- |
| 3,3 s | L'export parte subito, accanto a Qwen che sta rispondendo, senza scaricare niente: 196 MiB misurati |
| 3–19,7 s | La generazione aspetta che Qwen finisca di rispondere |
| 21 s | Parte la generazione: Wan carica e Qwen viene scaricato dentro la prenotazione |
| 67 s | Generazione finita: 46,8 s compreso il caricamento di Wan |
| 67–73 s | La coda ricarica Qwen da sola in **5,13 s**. Il modello video viene scaricato |
| dopo | Una domanda successiva nella stessa conversazione riceve risposta in 2,4 s |

**Esiti:**
- **Errori di memoria:** nessuno. Il massimo registrato è 7252 MiB su 8188.
- **Video generati:** entrambi sono nella galleria, a 832×480 e con 25 fotogrammi.
- **NVENC nella sandbox:** risolto. Con la GPU concessa, FilmCraft usa tra 94 e 257 MiB di memoria GPU in ogni export. In M2 non compariva mai sulla GPU e il file era identico a quello codificato sulla CPU. Il confronto delle dimensioni dei file (`ls`) non mi è ancora arrivato.

## Test di accettazione del piano

| Test | Esito |
| --- | --- |
| Su 8 GB, con Qwen caricato, una generazione video e un render di FilmCraft chiesti insieme: niente errori di memoria, ordine secondo le priorità, Qwen di nuovo disponibile alla fine | **Superato sul tuo PC**, con la seconda esecuzione per il ritorno di Qwen. È superato anche nei test automatici con una scheda simulata da 8 GB |
| Un render in corso non viene interrotto da una richiesta a priorità più bassa | **Superato.** Sul tuo PC una generazione in corso non è stata interrotta da un export. Nei test automatici un render non viene interrotto né da una richiesta a priorità più bassa né da una a priorità più alta |
| Il rapporto riporta i tempi di alternanza misurati | Scaricare Qwen: **0,55 s**. Ricaricarlo: **5,13 s**. Caricare Wan e generare: 46,8 s in tutto |

## Altri test

- **Test nuovi:** `tests/test_ganjalf_gpu_coordinator.py` (16 test) e uno in `test_ganjalf_creative_apps.py` (export vero di FilmCraft in coda). Tutti superati. Coprono:
  - priorità e ordine di arrivo;
  - un lavoro che ci sta accanto alla chat;
  - la chat che risponde, aspettata sia dai render sia dalle generazioni;
  - i modelli media scaricati prima della chat;
  - il caso senza spazio;
  - il caso senza lettura della memoria;
  - l'attesa troppo lunga;
  - la misura per processo;
  - l'attesa dei caricamenti;
  - la chat scaricata dall'arbitro e poi ricaricata;
  - `/sys` nella sandbox vera, in sola lettura;
  - la pagina Lavori, per il proprietario e per gli altri account.
- **Regressione:** 539 file, eseguiti in 6 parti, 37.836 test superati. Tutti i fallimenti compaiono anche senza M4, oppure sono test di rete o fallimenti noti di questo ambiente.
  - La prima esecuzione in un solo blocco si è fermata a fine corsa, dopo che il sistema aveva chiuso un processo di test per mancanza di memoria. Le 6 parti si sono chiuse tutte senza blocchi.
- **CI di `bf0f0a8`:** sono falliti due controlli che la mia regressione non comprendeva:
  - la lettura di `nvidia-smi` senza codifica dichiarata;
  - le nuove scritte della pagina Lavori, presenti solo in inglese e italiano.

  Corretti in `40f8713`: ora le scritte sono in tutte le 25 lingue e il controllo di parità passa. Tutto il resto della CI di `bf0f0a8` è verde.

## Problemi rimasti

1. **Contesto di Qwen dopo una generazione.** Se a scaricare Qwen è la coda, il contesto viene salvato: lo verificano i test automatici e la prima esecuzione sul PC, dove lo scaricamento è durato 0,55 s. Se invece lo scarica il caricamento di Wan, Qwen torna ma il contesto viene recuperato solo in parte: sulla domanda successiva sono stati riusati 61 token di prompt su 255.
2. **Sul tuo PC il ricaricamento con il contesto salvato non è stato provato.** È il caso in cui è la coda a scaricare Qwen: nella prima esecuzione il ricaricamento è fallito; nella seconda Qwen l'ha scaricato il caricamento di Wan.
3. **Una sola GPU.** Il coordinatore guarda la GPU 0. Con più schede, la coda va estesa.
4. **AMD e Mac:** senza lettura della memoria, i lavori sulla GPU vanno uno alla volta e la coda non scarica modelli per fare spazio.
5. **La generazione occupa tutta la GPU.** Mentre è in corso, nessun export parte, anche se ci starebbe. È voluto: Ganjalf non sa quanta memoria prenderà la generazione.
6. **Windows, Docker e WSL:** non provati, come per M0–M3.
7. **Decisione ancora aperta:** l'accesso completo nei progetti non creativi.
