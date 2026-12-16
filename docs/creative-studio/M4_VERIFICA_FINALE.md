# M4 — Verifica finale

Stato al 16/12/2026, pomeriggio. Prove reali eseguite solo su Linux (Nobara, RTX 4060 8 GB, driver 620.85.02). Modelli usati: Qwen4-35B-A3B UD-Q6_K_XL per la chat e Wan2.1 T2V 1.3B GGUF Q8_0 per i video. Nessun lavoro di M5 è iniziato.

Durante le prove ho acceso due cose, solo per il tempo delle prove: il cambio automatico del modello media e la GPU per FilmCraft. Alla fine sono di nuovo spente.

## 1. Problemi analizzati

1. **Contesto di Qwen recuperato solo in parte** dopo il caricamento di Wan: nel rapporto M4, 61 token riusati su 255.
2. **Generazioni Wan fallite a giorni alterni**, trovato durante questa verifica. Dopo che la coda ricaricava Qwen, la generazione successiva falliva: "wan2.1-t2v-1.3b needs about 4.4 GiB … 4.2 GiB is available". Falliva un giro sì e uno no.
3. **Confronto NVENC/CPU** rimasto in sospeso.
4. **CI** sui commit di M4.

## 2. Correzioni e commit

| Commit | Cosa corregge |
| --- | --- |
| `40f8713` | CI di M4: lettura di `nvidia-smi` con la codifica del testo dichiarata, e le scritte della coda GPU in tutte le 25 lingue. Era già nel rapporto M4 |
| `c92b8a3` | Dopo lo scaricamento di un modello di immagini o video, Ganjalf svuota di nuovo la cache GPU di torch finché si svuota o smette di calare, per al massimo 4 s, e scrive nel log quanta memoria ha restituito |

Il punto 1 non ha richiesto correzioni: l'analisi e le prove mostrano che il ripristino funziona (sezione 4).

**Il difetto del punto 2.** Esisteva già prima di M4: lo stesso succede se, subito dopo una generazione, si carica un modello di chat a mano. M4 lo faceva emergere ogni volta, perché ricarica Qwen subito dopo ogni generazione.

Dopo lo scaricamento di Wan, il processo Python di Ganjalf teneva ancora **1770 MiB** sulla GPU: è il valore letto con `nvidia-smi` sul tuo PC, contro i circa 600 MiB del solo contesto CUDA. Le conseguenze erano due:
- Qwen si ricaricava con meno GPU (4076 MiB invece di circa 5,5 GB), quindi più lento;
- la generazione successiva non trovava abbastanza memoria e falliva.

Il caricamento fallito liberava quella memoria, ed è per questo che il giro dopo riusciva.

La correzione agisce dove si vede l'effetto, cioè la cache di torch dopo lo scaricamento: non ho individuato quale oggetto del modulo video trattenga quella memoria al momento dello scaricamento.

## 3. Test eseguiti e risultati

**Test automatici**
- Due test nuovi per la correzione, tutti e due superati:
  - la cache viene svuotata finché cala;
  - ciò che resta in uso non fa aspettare più di circa 1 s.
- Coda GPU e arbitro: 116 test superati.
- Tutti i file di test che toccano l'arbitro (63 file): 5051 superati, 2 falliti. I 2 fallimenti richiedono la rete e falliscono anche senza le modifiche di M4.

**Sul tuo PC, prima della correzione:** 4 giri "risposta di Qwen → generazione Wan → ritorno di Qwen".
- Generazioni: fallite al giro 1 e al giro 3.
- Memoria dopo lo scaricamento di Wan: circa 2,95–3,05 GB.

**Sul tuo PC, dopo la correzione:** stessi 4 giri.

| Giro | Generazione | Memoria dopo lo scaricamento di Wan | Qwen ricaricato |
| --- | --- | --- | --- |
| 1 | riuscita | 1341 MiB | 7276 MiB |
| 2 | riuscita | 1340 MiB | 7277 MiB |
| 3 | riuscita | 1420 MiB | 7127 MiB |
| 4 | riuscita | 1378 MiB | 7316 MiB |

Un'altra generazione, lanciata dall'interfaccia prima della correzione, era fallita con lo stesso errore. È ripresa con successo al tentativo successivo.

## 4. Ripristino del contesto di Qwen

### Percorsi

**Scaricamento fatto dalla coda** (`ArbiterResidents.evict`):
1. fotografa il lancio del modello;
2. salva gli slot di llama-server su disco (`save_slots_for_resume`);
3. scarica il modello;
4. alla ricarica, `StudioChat.reload` rimette in coda il file salvato (`stash_unload_kv`);
5. il primo caricamento dello stesso GGUF lo ripristina (`note_model_loaded` → `restore_kv_resume`).

**Scaricamento provocato dal caricamento di Wan:**
1. la rotta video salva gli slot prima dello scambio (`save_chat_kv_before_swap`);
2. `_evict_chat` scarica Qwen e promuove il salvataggio a "contesto da ripristinare" (`commit_after_chat_unload`);
3. la coda annota il lancio (`chat_displaced`) e a fine coda ricarica;
4. il ripristino avviene come nell'altro percorso.

In entrambi i casi il contesto è quello di llama-server: gli slot con i loro checkpoint, salvati in `~/.ganjalf-studio/cache/llama-slots`. Il testo della conversazione invece è sempre nella cronologia della chat e viene rimandato per intero a ogni richiesta. Il contesto salvato fa risparmiare l'elaborazione del prompt; da solo non decide cosa il modello sa della conversazione.

### Da dove venivano i 61 token su 255

Venivano dal ragionamento di Qwen4. Quando il ragionamento è acceso, il modello toglie il ragionamento dalle risposte precedenti della conversazione: la nuova richiesta coincide con il contesto salvato solo fino all'inizio della risposta. Succede anche senza scaricare niente: nella prova di riferimento con il ragionamento acceso e senza scaricamenti, i token riusati sono stati 110 su 363.

### Scenari richiesti

Tutti con il ragionamento spento e temperatura 0, perché lì si vede se il riuso è completo. La domanda successiva chiede dettagli che stanno solo nella prima richiesta (nome dell'animale, codice, capo).

| Scenario | Token riusati | Risposta | Esito |
| --- | --- | --- | --- |
| Riferimento: nessuno scaricamento | 387 su 440: tutta la parte precedente | corretta | — |
| Qwen scaricato dalla coda per fare spazio a un export, con 300 MB di GPU occupati dal browser per simulare memoria scarsa. Scaricato in 0,55 s con il contesto salvato, ricaricato in 4,4 s | **412 su 465: tutta la parte precedente** | corretta | **superato** |
| Qwen scaricato dal caricamento di Wan e ricaricato da solo in 5,1 s | **387 su 440: tutta la parte precedente**. Risposta identica al riferimento | corretta | **superato** |
| Ciclo di 4 giri dopo la correzione, sempre con Wan | 302 su 337, 284 su 319 e 253 su 288: tutta la parte precedente. Un giro: **94 su 295** | corrette tutte e 4 | vedi sotto |
| Conversazione nell'interfaccia della chat, con generazione Wan e ritorno di Qwen | — | corretta ("Tilo", "maestrale 82", "Capo Caccia") | **superato** |
| La risposta già completata non viene persa né duplicata | La conversazione ha 4 messaggi: la prima risposta ha lo stesso id (`uJWDFAD`) e la stessa lunghezza di prima | — | **superato** |

Un llama-server appena riavviato parte senza cache. Quindi i token riusati dopo una ricarica possono venire solo dal contesto ripristinato: i log di llama-server lo confermano.

**Il giro da 94 su 295.** I log di llama-server mostrano che il contesto è stato salvato e ripristinato: "appended 2 context checkpoint(s)", con checkpoint a 34 e 94 token. Qwen4-35B-A3B è un modello ibrido: una parte dei suoi strati tiene uno stato riassuntivo invece di una cache per ogni token. llama-server può riusare quello stato solo in due modi:
- se la nuova richiesta continua esattamente dalla fine della risposta precedente;
- altrimenti, ripartendo dall'ultimo checkpoint, che qui era a 94 token.

Quando il testo della risposta, ritrasformato in token, non coincide del tutto con i token generati, llama-server riparte dal checkpoint.

**Prova di controllo:** la stessa conversazione **senza nessuno scaricamento** ha riusato **94 su 339**. Quindi non è un difetto del ripristino: è un comportamento di llama-server con questo modello, uguale con e senza scaricamento, e dipende dal testo della risposta.

**Esito.** Il contesto viene recuperato fino a dove llama-server lo riuserebbe anche senza scaricare niente, quindi M4 non perde contesto. Il test non è superato senza riserve: per alcune risposte llama-server riusa solo la parte fino all'ultimo checkpoint, con o senza scaricamento.

## 5. Confronto NVENC/CPU

Stessa sequenza (`desktop.fcproj`, 5,5 s, 1280×720 a 30 fps). FilmCraft gira nella sandbox. I test sono 3 export con la GPU concessa e 3 senza.

| | GPU (NVENC) | CPU |
| --- | --- | --- |
| Codec | H.264 High, yuv420p, 1280×720, 30 fps | uguale |
| Livello H.264 | 3.2 | 4.1 |
| Bitrate | 7,10 Mbit/s | 9,86 Mbit/s |
| Dimensione | 5.107.234 byte (uguale in tutti e 3) | 7.005.041 byte (uguale in tutti e 3) |
| Durata del video | 5,504 s | 5,504 s |
| Durata dell'export, avvio di FilmCraft compreso | 1,5 / 1,7 / 5,6 s | 1,5 / 1,1 / 1,1 s |
| Memoria GPU del processo FilmCraft | 257 MiB, misurata dal driver. Memoria totale +269–276 MiB | nessuna |

- **Qualità:** tra i due file l'SSIM è 0,9997 e il PSNR medio è 57,3 dB, con minimo 54,2 dB. Nessuna differenza visibile.
- **Conclusione:** l'encoder hardware viene usato davvero e produce un file valido.
  - In M2, con la GPU concessa, il file era identico a quello della CPU: 6.978.272 byte, lo stesso numero di `filmcraft.mp4`.
  - Sulla durata non c'è un vantaggio misurabile: il clip è corto e domina l'avvio di FilmCraft.
  - Il terzo export con GPU (5,6 s) è un valore anomalo che non ho spiegato.

## 6. Stato della CI

- **`40f8713`:** Backend CI e Frontend CI **superate**: erano i due falliti su `bf0f0a8`. Superate anche interfaccia, API e GGUF, compreso Windows, più Lint, Wheel, Tauri, Kaggle T4 e studiobench.
  - Core, audit di sicurezza e lint dei trigger risultano **annullati**, perché i commit successivi hanno avviato esecuzioni nuove.
- **`c92b8a3`:** audit di sicurezza e lint dei trigger **superati**, insieme a Windows, API, GGUF, Wheel, Lint, Kaggle e studiobench.
  - Al momento del rapporto Backend CI e Interfaccia erano ancora in corso, Core in attesa.
- **Traduzioni della pagina Lavori:** il controllo di parità in modalità stretta passa per tutte le 25 lingue.

## 7. Problemi ancora aperti

1. **Riuso parziale del contesto con modelli ibridi** (sezione 4). Dipende da llama-server e succede anche senza scaricamento. Si potrebbe migliorare con un checkpoint alla fine di ogni risposta. È fuori dal perimetro di M4: non l'ho toccato.
2. **Ragionamento acceso.** Il ragionamento tolto dalle risposte precedenti limita sempre il riuso all'inizio della richiesta, con o senza scaricamenti.
3. **Causa della memoria trattenuta da Wan.** Non ho individuato quale oggetto del modulo video tenga la memoria al momento dello scaricamento: la correzione la recupera subito dopo. Il log di Ganjalf ora riporta quanta ne restituisce ("torch cache … MiB -> … MiB").
4. **Export con GPU a 5,6 s:** un caso anomalo su tre, non spiegato.
5. **CI di `c92b8a3`:** Backend, Interfaccia e Core erano ancora in corso alla consegna.
6. **Decisione aperta:** l'accesso completo nei progetti non creativi. Non l'ho toccato.

## 8. Limiti hardware e di piattaforma

- **Piattaforme:** tutto è provato solo su Linux, con una sola GPU NVIDIA da 8 GB. Windows, Docker e WSL non sono provati.
- **AMD e Mac:** senza lettura della memoria la coda fa girare i lavori sulla GPU uno alla volta. La correzione di `c92b8a3` vale per torch su CUDA: altrove non fa nulla.
- **Più GPU:** il coordinatore guarda solo la GPU 0.
- **Memoria simulata:** per la prova con la memoria scarsa ho occupato 300 MB di GPU dal browser, con WebGL. Su 8 GB con Qwen4 Q6, la memoria libera varia tra 570 e 840 MiB secondo il caricamento: a volte basta per l'export, a volte no.

## 9. Giudizio conclusivo

Il coordinatore funziona come previsto da M4:
- non ha prodotto nessun errore di memoria;
- ha rispettato le priorità;
- non ha interrotto né lavori né risposte;
- ha ricaricato Qwen ogni volta;
- ha ripristinato il contesto in entrambi i percorsi.

La verifica ha trovato e corretto un difetto che rendeva instabile l'alternanza tra Qwen e Wan: dopo la correzione 4 giri su 4 sono riusciti, con la memoria pulita a ogni giro. Il limite rimasto sul contesto dipende da llama-server con i modelli ibridi, non da M4, ed è documentato.

Considero M4 stabile su Linux con una GPU NVIDIA, a condizione che la CI di `c92b8a3` finisca verde. Su Windows, Docker e WSL non posso dichiararlo.
