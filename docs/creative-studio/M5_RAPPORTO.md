# Rapporto M5 — Generazione locale e remota

Stato al 16/12/2026, sera. Commit:
- `e29b21c`: generazione con stime, limiti di spesa e conferme;
- `dc50f96`: l'agente non resta più bloccato dal proprio turno di chat (trovato nella prova sul tuo PC);
- `63c39df`: import sbagliati nei generatori di voce e di immagini remote (trovato nella prova sul tuo PC);
- `beb711b`: Qwen ricaricato dopo una voce locale (trovato nella prova sul tuo PC);
- `88bebc6`: lo strumento dell'agente aspetta che Qwen sia davvero tornato (trovato nella prova sul tuo PC).

In questo rapporto un test conta solo se è stato eseguito davvero.

**Le tue decisioni per M5:**
- limiti di spesa a 0 €: ogni generazione a pagamento chiede conferma;
- nessun provider remoto acceso per ora;
- FLUX.2-klein-4B per le immagini e Chatterbox multilingue per la voce, tutti e due in locale.

## Cosa è stato fatto

| Parte | File | Cosa fa |
| --- | --- | --- |
| Impostazioni | `core/creative/generation/settings.py` | Per ogni tipo di contenuto (immagine, video, voce, musica) ci sono tre impostazioni. **Modalità**: solo locale, locale con riserva remota, oppure remoto preferito. **Modello locale**. **Provider remoto**: deve essere già configurato in Ganjalf, con il prezzo che indichi tu. Ci sono poi due limiti in dollari: per progetto e per mese. Tutto sta nel database di Ganjalf, non in `creative.json`, perché altrimenti un agente potrebbe alzarsi i limiti da solo. Un progetto può avere modalità, modelli e limite di progetto suoi; il limite mensile resta quello dell'account |
| Regole | `core/creative/generation/decide.py` | **Solo locale**: aspetta la GPU e non va mai in remoto. **Locale con riserva**: va in remoto solo quando la GPU è occupata, se c'è un provider e il costo rientra nei limiti. Sopra il limite chiede conferma. Se non c'è un provider, aspetta la GPU. **Remoto preferito**: va in remoto se il costo rientra nei limiti, altrimenti chiede conferma. Un costo che Ganjalf non sa calcolare, perché non hai indicato un prezzo, chiede sempre conferma. `local: true` genera sempre in locale e costa 0 |
| Stima | stesso file e `service.py` | Prima di generare dice dove andrà la generazione, quanto tempo e quanta memoria GPU hanno richiesto le generazioni precedenti con lo stesso modello, la coda GPU di adesso e il costo remoto con la sua base di calcolo. Il costo remoto si calcola per immagine, per secondo d'audio o per 1000 caratteri. Prima della prima generazione il tempo è "sconosciuto": non viene inventato |
| Conferme | `service.py`, `storage/creative_db.py`, `routes/creative.py` | Un costo sopra il limite crea una conferma in attesa. L'agente riceve un id e deve chiederti di approvare. Solo tu, dall'app, puoi approvare o rifiutare: né l'agente né una chiave API possono farlo. Una conferma vale per quella richiesta esatta, si usa una sola volta e il costo approvato conta nei limiti |
| Generatori | `core/creative/generation/runners.py` | Immagine locale: carica il modello con lo stesso percorso del cambio automatico di Ganjalf, genera e scarica. Voce locale: salva la chat con il suo contesto, carica il modello voce, genera, scarica il modello voce e ricarica la chat. Immagine e voce remote: usano le stesse strade delle pagine Immagini e Audio con una connessione salvata. Le generazioni locali passano tutte dalla coda GPU di M4 |
| Senza rete | stesso file e `service.py` | Se il provider non si raggiunge (rete, DNS, timeout), la generazione passa in locale quando c'è un modello locale, e non costa niente. Un provider che risponde con un errore è un'altra cosa: non si ripiega in locale e il motivo viene riportato |
| Registro | `service.py`, `storage/creative_db.py` | Ogni file finisce in `assets/generated/images/` o `assets/generated/voice/`. In `creative.json` resta la sua voce, con un blocco `generation`: dove è stato generato, modello, provider, parametri, costo e da dove viene il costo, secondi, picco di memoria GPU e chi l'ha chiesto. C'è anche una riga nel registro delle spese di Ganjalf: da lì si calcolano i limiti e le stime successive |
| Strumento dell'agente | `service.py`, `tools.py`, `chat_completions.py`, `agent_toolset.py` | `creative_generate` compare solo nei progetti creativi. Può generare, stimare (`estimate_only`) o generare in locale (`local`). Per eseguirlo chiede il permesso come `creative_app`, sia in "Chiedi" sia in "Automatico" |
| API | `routes/creative.py` | Lettura e modifica delle impostazioni (account e progetto), stima, generazione, elenco e risposta alle conferme, spese del mese. Le modifiche e le risposte alle conferme sono rifiutate con una chiave API |

**Non fatto in M5:**
- l'interfaccia per impostazioni e conferme: arriva con M7. Per ora si usa solo l'API dall'app;
- video e musica nello strumento: le impostazioni li prevedono già, ma lo strumento genera solo immagini e voce.

## Prova sul tuo PC (RTX 4060, 8 GB)

Partenza: Qwen4-35B-A3B Q6_K_XL caricato, circa 7,1 GB occupati. Progetto QA-CREATIVE-1. Impostazioni salvate con la tua approvazione: FLUX.2-klein-4B e Chatterbox, solo locale, limiti a 0 €.

| Prova | Risultato |
| --- | --- |
| Stima prima della prima immagine | Locale, costo 0, tempo "sconosciuto finché non ha generato una volta", 668 MiB liberi, coda vuota |
| Immagine dall'app, 1024×576 | Fatta in **90,3 s**: scarica Qwen, primo caricamento di FLUX dal disco, genera, scarica FLUX. Qwen ricaricato in **6,0 s**. Ho guardato l'immagine ed è corretta. File, voce in `creative.json` e riga nel registro presenti |
| Due immagini chieste insieme | La seconda ha aspettato la prima in coda (**8,3 s**). Tempi: **10,0 s** e **8,4 s**, con FLUX già nella cache del disco. Qwen ricaricato una sola volta, alla fine (**5,4 s**) |
| Voce con il tuo campione (prima prova) | **5,96 s** di audio in **9,3 s**, costo 0. Hai ascoltato: la voce ti somiglia; i glitch erano del tuo lettore VLC, con un altro programma non ci sono. **Errore:** Qwen non è tornato, perché Chatterbox occupava il posto della chat → corretto in `beb711b` |
| Voce dopo la correzione | **4,32 s** di audio in **14,0 s**. Picco della scheda **7358 MiB**. Prima era caricato Qwen e dopo è tornato Qwen |
| Agente in chat, primo tentativo | **Errore:** la generazione aspettava la fine della risposta della chat, ma quella risposta era proprio il turno che aspettava lo strumento. Fermato con Stop → corretto in `dc50f96` |
| Agente in chat, secondo tentativo | Partito subito: immagine in **16 s**, Qwen ricaricato in **5,1 s**. **Errore:** lo strumento ha restituito il risultato prima che Qwen fosse pronto e la risposta si è interrotta (nel log: "Invalid port: 'None'") → corretto in `88bebc6` |
| Agente in chat, terzo tentativo | Immagine in **18 s**, Qwen ricaricato in **5,0 s**. Lo strumento ha restituito il risultato dopo **22,6 s**, a Qwen pronto. La risposta è continuata e ha riportato correttamente percorso, modello, dove è stata generata e costo 0 |
| Contesto dopo la generazione | Domanda senza strumenti su un dettaglio di un test precedente della stessa chat (quale symlink era stato creato e verso quale file puntava). Risposta corretta: `renders/s.mp4` → `../assets/source/clip_a.mp4`, al passo 2 del secondo test |

**Contesto ritrovato solo in parte:** dopo il ricaricamento Qwen ha rielaborato una parte del prompt (8192 token su 14.922). È il limite di llama-server con i modelli ibridi, documentato in `M4_VERIFICA_FINALE.md`: non lo introduce M5. Le risposte sono rimaste corrette.

**Dati da non confondere:**
- il tempo dell'agente comprende l'attesa del ricaricamento di Qwen;
- il picco di memoria è il massimo della scheda intera mentre la generazione teneva la GPU, non la memoria del solo modello.

## Test automatici (eseguiti in questa sessione)

| Gruppo | Risultato |
| --- | --- |
| M5, `test_ganjalf_creative_generation.py` | **27 passati**. Coprono: valori predefiniti e controllo delle impostazioni; tutte le regole di decisione; generazione locale con registrazione; "solo locale" che aspetta la GPU e non va mai in remoto; remoto sotto il limite con costo registrato; sopra il limite conferma che solo l'app può approvare, valida per quella sola richiesta e una sola volta; costo rifiutato mai speso; ripiego in locale senza rete; costo al secondo calcolato sull'audio prodotto; strumento offerto solo nei progetti creativi; chiave API rifiutata; turno dell'agente che non si blocca e aspetta il ritorno della chat; nomi importati dai generatori reali che esistono; errore di un generatore riportato senza 500; voce che scarica il proprio modello prima di ricaricare la chat |
| Coda GPU e progetti creativi | **178 passati**, 5 saltati |
| File che toccano arbitro, scambio chat/immagine, audio e progetti creativi (71 file) | **5666 passati**, 25 saltati, 2 falliti. I 2 falliti (`test_decision_serving` e `test_video_routes`) falliscono anche sul codice prima di M5 (`c92b8a3`): mancano modelli scaricati e qui non c'è rete. Non sono regressioni di M5 |
| Test che controllano tutto il codice | Passati, tranne 3 test di `test_gguf_header_delta` che richiedono la rete e falliscono anche senza le modifiche di M5 |
| Strumenti, permessi e agenti | Passati (`test_ganjalf_agent_toolset`, `test_tool_policy_*`, `test_agents_md`, `test_coding_agents`). Eseguiti su `e29b21c` |

La CI su `88bebc6` era ancora in esecuzione quando ho scritto questo rapporto.

## Cosa non è provato dal vivo

| Cosa | Perché | Come è coperto ora |
| --- | --- | --- |
| Provider remoti (immagine e voce) | Nessun provider acceso: è una tua decisione | Solo test automatici con provider simulati. Secondo il piano, **M5 non è completo** finché non si prova con un provider compatibile |
| Costo registrato uguale a quello del provider | I provider non restituiscono quanto hanno addebitato davvero | Ganjalf registra il costo calcolato dal prezzo che indichi tu, e dice che viene da lì. Il confronto con la fattura va fatto quando accenderai un provider |
| Ripiego in locale con la rete spenta | Serve un provider remoto | Test automatico con un provider simulato irraggiungibile |
| Approvazione delle spese dall'interfaccia | L'interfaccia arriva con M7 | API provata nei test: l'app approva, la chiave API no |
| Video e musica | Non sono nello strumento di M5 | — |
| Windows, Docker e WSL | Non provati | I percorsi usano solo `os.path` e la coda di M4. **Le prove Windows restano da fare** |

## Condizioni rispettate

- **LAN, accesso remoto, dispositivi, provider:** non modificati. Il remoto usa le connessioni già configurate e le stesse strade delle pagine Immagini e Audio.
- **Sicurezza:** nessun meccanismo disattivato. Impostazioni, limiti e conferme non sono modificabili da un agente né da una chiave API. `assets/source` resta intoccato: i file generati vanno in `assets/generated/`.
- **Full access nei progetti non creativi:** non toccato.
- **Nei commit:** nessun segreto e nessun file generato.
