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

## 21 dicembre — secondo collaudo di ripresa

La revisione ha finalmente prodotto un verdetto strutturato. Il draft ha
superato il controllo tecnico; il revisore ha verificato la leggibilità dei
titoli e le regole visive, ma ha segnalato un conflitto fra i guadagni
espliciti del mix e la correzione di loudness, e non poteva certificare
le impostazioni vocali dai pixel. La consegna è rimasta bloccata.

Correzione:
- Regole opzionali di guadagno lineare: `video_gain_min`,
  `video_gain_max`, `voice_gain`, `music_gain`; riconosciuta anche
  la formulazione precedente esplicita IT/EN. Le regole ambigue restano
  da esaminare, non vengono eliminate. Ripristinare i guadagni scena
  conformi (preferire il valore precedente in cronologia); non modificare
  la colonna sonora approvata. Registrare le correzioni nella cronologia.
- Mastering del solo audio combinato, dopo l'export, con FFmpeg
  in sandbox, video copiato senza ricodifica, limiter e nuova misura
  LUFS; se fallisce conservare l'export originale e non dichiarare
  riuscita la normalizzazione. Il certificato del draft rimane obbligatorio.
- Controllare le regole per tipologia di evidenza: pixel per i requisiti
  visivi; parametri registrati e provenienza per modello, lingua e mix.
  Non dichiarare verificati ascolto, pronuncia, dinamica, consenso alla
  clonazione o fatti storici in assenza delle rispettive evidenze.
- GitHub sul commit precedente ha concluso 16 workflow con successo,
  1 saltato (Mac); nessun workflow fallito.
- Test di regressione: 123 passati, 1 saltato con harness di solo test
  su media sintetici; il probe di isolamento del runner cloud è bloccato
  dal suo ambiente. Prova FFmpeg reale su segnale sintetico: video hash
  invariato, loudness corretto, export preservato in caso di errore.
  Cinque test mirati finali, quattro test UI, typecheck e Ruff: OK.
  Nuova CI GitHub e nuova prova live sul PC ancora da verificare.

M8 ancora in corso. Non approvare al posto dell'utente né trasformare
un controllo non verificato in un successo; in particolare l'ascolto e
l'approvazione umana del film vanno provati separatamente.

## 21 dicembre — terzo collaudo di ripresa e verifica umana

Sul PC reale il draft FilmCraft (30,016 s) ha raggiunto -16,8 LUFS,
zero difetti e zero avvisi. I guadagni approvati sono stati preservati.
Il revisore ha concluso in circa due minuti: quattro regole verificate,
due non verificabili senza evidenza umana (consenso all'uso della voce;
fonte storica e ascolto/pronuncia). Nessuna consegna dichiarata.
Il riferimento storico generale è riscontrabile nelle comunicazioni A2A
sulla centrale di San Bernardo e il bacino del Truzzo dal 1928; non è
una identificazione automatica delle riprese.

Il nuovo passaggio QC consente esclusivamente al proprietario autenticato
dall'app di fornire evidenza per le singole regole non verificate, mai
per regole fallite o difetti tecnici. La richiesta e l'attestazione vivono
nel DB account, vincolate all'hash del draft, al report e al manifest
approvato. Le API key non possono attestare. Variazioni del draft, del
report o del manifest invalidano la richiesta. L'anteprima serve solo il
draft esatto; il direttore riprende la consegna senza rigenerarlo quando
le evidenze sono valide, conservando il verdetto macchina originale e
la provenienza delle evidenze nel report. Il report precedente non viene
sigillato retroattivamente: serve un nuovo passaggio QC.

Regressione locale: 170 passati, 2 saltati, 2 falliti per il probe
bubblewrap reale del runner cloud (eseguibile non attestabile come
root-owned). Harness FFmpeg limitato alle fixture sintetiche di test,
nessuna modifica alla sandbox di produzione. Ultimi 4 test backend
mirati passati (inclusi attestazione e consegna dello stesso draft),
6 test UI passati, typecheck OK. CI del commit 587cf0d: 16 workflow
riusciti, 1 saltato, nessun fallimento. Nuova CI da controllare.

M8 ancora aperta: ripetere QC sul PC, chiedere le attestazioni reali
al proprietario dopo l'anteprima, verificare export finale e report.
M9 non iniziata. Non pubblicare materiali personali o evidenze private.

## 21 dicembre — autorizzazione distinta dal verdetto

Nuovo test reale dopo 7b8f88d: zero difetti/avvisi tecnici, cinque regole
su sei superate; il revisore ha classificato l'assenza del consenso
vocale registrato come fallimento invece che come evidenza mancante.
Il report e il draft sono rimasti intatti. Non convertire il verdetto
fallito in passato. Il proprietario ha fornito esplicita autorizzazione
nella conversazione esterna, ma il server non riceve quella conversazione.

Ora la UI Qualità e consegna mostra una autorizzazione vocale separata,
anche quando manca un report QC o un controllo è fallito. L'attestazione
è consentita solo dall'account proprietario nell'app e risiede nel DB,
vincolata alle selezioni locali salvate e agli hash delle tracce effettive
del progetto. Un take sostituito o manomesso necessita di verifica e
nuova autorizzazione. La pipeline sospende QC prima dell'export se manca
questa autorizzazione; la verifica di consegna la ricontrolla. Il
revisore riceve la conferma dal server come evidenza di solo consenso,
non come approvazione della qualità del film. Un vero fallimento del
revisore resta bloccante. Il report finale conserva la conferma.
I quattro test backend mirati e tre test UI sono passati, Ruff e typecheck OK.
Regressione backend: 100 passati, 2 saltati, 2 esclusi (probe Bubblewrap cloud già noto); nuova CI da verificare.
Serve registrare l'autorizzazione nell'app, ripetere QC e verificare
ascolto e consegna; M8 non è ancora chiusa.

## 21 dicembre — copertura multi-account QC

La CI del commit 7b8f88d ha segnalato esclusivamente due endpoint QC
non censiti nella matrice di isolamento degli account (test
`test_object_route_factory_completeness`). Aggiunti tre factory per
anteprima draft, attestazione evidenze e autorizzazione voce, con
fixture sintetiche di progetto, draft sigillato e consenso. Provati
con autenticazione reale: proprietario su risorsa propria, proprietario
su risorsa altrui, account corrispondente non proprietario, altro
account, non autenticato e disattivato. Tutti i 19 test mirati passati,
Ruff e formatter OK. Nessun cambio al runtime o alle policy di accesso.

## 21 dicembre — consegna reale v1 e persistenza dello stile

Test sul PC del proprietario, dalla UI Brave. Autorizzazione vocale
registrata nell'app e ancora presente dopo riapertura (cinque take);
il revisore ha verificato il consenso specifico, senza attribuirgli
valore di ascolto. Il primo nuovo controllo ha superato quattro
regole su sei: contrasto del secondo titolo insufficiente secondo
il revisore, attribuzione geografica non verificata per una lettura
troppo forte del divieto di identificare il lago. Nessun bypass o
modifica del rapporto. Il direttore ha tentato un edit di stile:
timeline.edit ha restituito successo ignorando i parametri sconosciuti.
Ha quindi provato un backplate direttamente sul progetto FilmCraft
(con backup), misurando e confrontando frame reali. Quel cambiamento
non era garantito alla ricostruzione dell'OTIO dal manifest.

La successiva prova completa sullo stesso runtime ha prodotto v1
direttamente dalla pipeline: 0 difetti tecnici, 0 avvisi, 6/6 criteri
superati, 30,016 s, 1280x720, 72,72 MB. L'anteprima privata in-app
ha caricato il video con readyState=4 e senza errori. Il nuovo
revisore ha accettato il contrasto del titolo; non assumere che il
backplate manuale sia persistito (la pipeline ricarica il manifest).
Nei diversi run il verdetto sul contrasto è variato. La riproduzione
vocale era configurata in locale in italiano, con consenso verificato,
ma né il revisore né l'assistente esterno hanno ascoltato l'audio.
Il proprietario deve ancora giudicare pronuncia, mix, ritmo e montaggio.
M8: consegna tecnica reale raggiunta, accettazione umana ancora aperta.
Non fare una nuova consegna per sovrascrivere v1.

Correzione strutturale indipendente dal film consegnato: title_style
outline (compatibile/default) o contrast (backplate scuro + stroke
più forte), validato in creative_scene, media JSON e OTIO. La scelta
è della singola scena, registrata nella produzione, non cambia
la struttura approvata; invalida invece una precedente certificazione
QC. FilmCraft headless e desktop usano gli stessi parametri; FFmpeg
disegna un box semitrasparente. Il contratto timeline.edit ora accetta
title_style e rifiuta argomenti non supportati invece di ignorarli.
Chiarito al revisore il significato dei divieti di attribuzione senza
trasformarli in richieste di prova del contrario; non è un via libera
per affermazioni storiche non supportate. Nessun nuovo costo remoto.

Sette regressioni mirate passate, incluso render reale FFmpeg su
sfondo luminoso e adapter desktop/headless simulati. Ruff OK.
Regressione con Bubblewrap attestato: 125 superati, 7 saltati, 7 falliti
per il probe socket del runner cloud (OS_ISOLATION_UNAVAILABLE).
La suite più ampia nel cloud presenta limiti di Bubblewrap/socket
e dipendenze del bridge; non dichiararla verde. In particolare,
il nuovo backplate tramite MCP FilmCraft va ancora provato sul PC
reale dopo aggiornamento; non alterare v1 per questa prova.
CI precedente c025939: tutta Backend CI verde, Core ancora in corso
al momento del controllo. La nuova CI non ha ancora un verdetto.
Nessun dato personale, immagine o traccia vocale pubblicata.

Nota per Claude: la consegna v1 è un vero export, non un report
simulato. Prima di chiudere M8 chiedere la valutazione del proprietario;
per M9 mantenere distinta la correzione di stile persistente
dall'editing diretto nell'applicazione. Annotare anche l'occasionale
errore del browser su chunk JS di una build precedente dopo aggiornamento,
risolto da refresh; verificare eventualmente un gestore di stale chunks.

## Accettazione del risultato da parte del proprietario

Il proprietario ha visionato il trailer v1 e lo ritiene accettabile,
precisando che il risultato è uguale ai filmati di prova già condivisi.
Non attribuire a questa prova un miglioramento estetico o della voce
rispetto alle prove precedenti: l'accettazione è generale, non una
valutazione separata di ogni componente audiovisivo.

M8 chiusa per consegna reale e accettazione umana del risultato.
Resta da provare separatamente il nuovo stile contrast tramite MCP
FilmCraft sul PC reale, senza modificare o sovrascrivere v1.
Al momento della chiusura, CI del runtime d349a6a: 13 workflow
riusciti, 1 saltato (Mac), Core ancora in corso, nessun fallimento.
M9 è il prossimo passaggio; non è inclusa in questa chiusura.
