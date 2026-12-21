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
