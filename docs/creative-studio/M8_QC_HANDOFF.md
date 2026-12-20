# M8 — Nota tecnica per il prossimo agente

Il collaudo di ripresa ha confermato il nuovo piano creative-voice, la
sostituzione di un take troppo lungo, la riassociazione alla scena e il
superamento dei controlli tecnici sul nuovo draft. La revisione visiva ha
ricevuto le immagini, ma ha raggiunto il limite prima del verdetto.
Il direttore ha bloccato correttamente la consegna.

Correzioni:
- La riparazione della voce riutilizza la voce del take precedente quando
  non è specificata una voce nel brief. Se manca un riferimento necessario,
  non seleziona un'altra voce per supposizione.
- Il revisore riceve il contesto di produzione e le misure dal direttore,
  trova le contact sheet con view_image, può richiedere un batch aggiuntivo
  di fotogrammi e deve poi dare il verdetto senza altri tool. Nessuna
  evidenza mancante è considerata una verifica superata.
- La UI distingue esito tecnico, visivo e motivi di una consegna bloccata.
- Corretto il drift di formattazione tramite il formatter ufficiale del repo.
  Verifiche: 119 test pipeline/supervisore passati, 1 saltato (fixture
  sintetiche FFmpeg con harness di test); 16 test formatter passati;
  Ruff e typecheck OK; 4 test frontend Creative Studio passati.

M8 non è ancora chiusa. Ripetere il collaudo dopo il riavvio, verificare
il verdetto strutturato, la consegna del draft verificato e la revisione
umana di qualità visiva e sonora. Non disabilitare CI, LAN, aggiornamenti
llama.cpp o sandbox; non pubblicare asset privati.
