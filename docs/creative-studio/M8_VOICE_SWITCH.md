# M8 — richiesta vocale locale e cache audio.cpp

Nel collaudo M8, il build e la grafica locale sono arrivati alla fase Sound. Le richieste vocali hanno fallito con un messaggio fuorviante che chiamava un modello TTS «music model» e suggeriva di attivare il cambio modello globale via API. Il runner M5, invece, autorizza già il cambio per la singola richiesta in-process e vieta il download automatico.

La regressione riprodotta in test è il caso in cui il resolver non trova un modello audio.cpp completo nella cache. Ora il percorso locale-only termina con `needs_download kind=tts`, prima di recuperare una vecchia residenza o eseguire un cambio di modello. Il normale rifiuto a cambio globale disattivato resta efficace e identifica correttamente la voce, non la musica. Non sono state modificate le impostazioni API né le policy di accesso, e il download non viene avviato.

Test mirati: 5 passati (due nuove regressioni e tre casi preesistenti di rifiuto audio.cpp). Selezione di regressione voce/colonna sonora: 14 passati. La verifica con audio realmente prodotto resta da fare: l'assenza del modello nel selettore locale va confermata e risolta. Un modello Chatterbox clone-only richiede inoltre una voce di riferimento scelta e autorizzata dall'utente, non una voce inventata dall'agente. Nessun formato di progetto, approvazione o asset sorgente viene modificato da questa correzione.
