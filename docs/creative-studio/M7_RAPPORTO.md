# M7 — Interfaccia Creative Studio

20 dicembre 2026. Handoff per Claude e per chi riprende il progetto: M6 è su main
(merge b492851); per decisione del proprietario, si lavora su main da qui in avanti,
senza aspettare ogni workflow durante lo sviluppo. Non eliminare né indebolire i test.

## Interfaccia implementata

Nel menu di un progetto (account proprietario) scegliere **Creative Studio**.
L'attivazione è esplicita, non sovrascrive i file già presenti. La pagina, raggiungibile
anche da LAN, è indipendente dal ciclo di vita della chat e legge lo stato dal backend.
Presenta cinque viste:

- Storyboard: brief, ordine e durata delle scene, materiali/titoli/voce, sei fasi,
  prossima azione e approvazione umana. L'approvazione dall'app usa l'identificativo
  della richiesta e SHA-256 della versione vista; respinge sia una nuova richiesta
  sia un documento modificato. La vecchia approvazione con codice in chat resta.
- Risorse: importazione da percorsi sul server, controllo SHA-256 degli originali,
  elenco e anteprima/scaricamento di immagini, video e audio registrati.
  L'endpoint non accetta un percorso arbitrario, non serve symlink o formati attivi,
  e richiede l'account proprietario. Anteprime in browser fino a 128 MiB.
- Generazione: scelta locale/remota per tipo, connessioni già configurate, modello
  e prezzi, limiti USD di account/progetto, conferma o rifiuto espliciti delle spese.
  Nessuna spesa viene avviata dal pannello. Conferma e successiva esecuzione restano
  separate. Il limite mensile è dell'account e non sovrascrivibile per progetto.
- Applicazioni: disponibilità/capacità di FilmCraft e FFmpeg, installazione della
  versione verificata, concessioni di GPU e cartelle esterne in sola lettura.
  Ponte desktop: selezione dispositivo e radice autorizzata, associazione, avvio
  e arresto sessione FilmCraft tramite API già esistenti.
- Qualità e consegna: rapporto QC con esiti e misurazioni; versioni consegnate,
  materiali e modifiche registrate dopo l'approvazione.

Il direttore continua a scrivere brief/storyboard e a eseguire le fasi dalla chat
del progetto: l'interfaccia non genera richieste agentiche da sola. Le modifiche
di M7 non cambiano la coda GPU, i modelli, la LAN o i meccanismi di sandbox di M1–M6.
Interfaccia in italiano e inglese; altre lingue usano l'inglese. L'importazione
degli originali usa percorsi server, non un uploader del dispositivo remoto.
Il collegamento desktop non trasferisce automaticamente gli originali.

## CI — problemi rilevati sui job precedenti M6

1. a-f: test isolamento account ancora in attesa di {"runs": []}, ma il contratto
   attuale aggiunge browserActionClaims. L'assert continua a esigere lista vuota.
2. m-r: MCP 2.4 applica il binding all'issuer alle credenziali OAuth. La prova
   parallela deve simulare l'effettivo login/discovery con issuer e token associati;
   senza dati di discovery la SDK rifiuta il refresh non associato. Non è stato
   disattivato il controllo di sicurezza della SDK.
3. Version Compat: la conversion map upstream ha aggiunto glm_moe_dsa alla
   famiglia non-fused; aggiornato il carve-out e la relativa regressione.
   TRL main ha trasformato l'elif PEFT in un if multilinea; la riscrittura ora
   riconosce entrambe le forme mantenendo il successivo grad-checkpointing.
   Il test di compatibilità applica la regex di produzione al sorgente reale.

## Verifiche e limiti

- 5 test mirati backend superati, inclusi HTTP approvazione/risorse/QC e isolamento account.
- 2 test contrattuali frontend superati (mutazioni non ritentate, conflitto leggibile).
- Suite frontend completa: 16.652 passati, 1 skip, 0 fallimenti (eseguita prima
  dell’ultima aggiunta dei due test contrattuali, che sono stati eseguiti a parte).
- Typecheck e lint dei nuovi moduli eseguiti localmente.
- Regex TRL verificata su sorgente upstream main, v1.4.0 e v1.9.2.
- Suite creative locale più ampia: 104 passati, 7 saltati, 10 falliti per l'ambiente
  sandbox (controllo positivo socket non permesso, FFmpeg/sandbox); la suite desktop
  non è stata raccolta perché manca uvicorn. Il container locale non ha MCP/FastMCP,
  quindi le prove OAuth complete devono girare su GitHub Actions.
- Non è stato possibile riaprire la conversazione di Claude o usare la scheda
  del browser dell'utente in questa sessione. Le prove UI reali sulla macchina,
  inclusi impaginazione, media, riconnessione mobile e FilmCraft, restano da fare.
  Non dichiarare conclusa la verifica end-to-end di M7 prima di queste prove.
