# Guida per chi ospita

## Dare l'accesso

1. Impostazioni, **Account**, «Crea account»: scegli un nome e consegna il codice di configurazione a voce o con un messaggio privato.
2. Dal menu dell'account puoi rinominarlo, limitare i modelli, rigenerare il codice, disattivarlo o eliminarlo.
3. Lascia spento «Connessioni locali e di rete»: serve solo se l'ospite deve usare un server della tua rete.

«Ferma i suoi lavori» interrompe risposte, programmi in sottofondo e immagini, e lascia l'account attivo. Disattivare un account chiude le sue sessioni e ferma i suoi lavori. Eliminarlo toglie l'accesso; i suoi dati vengono messi da parte, non cancellati.

## Dare un archivio da consultare

1. Copia l'archivio in una cartella del computer, fuori da quelle di Ganjalf.
2. Impostazioni, Account, menu dell'account, **Cartelle da consultare**, «Aggiungi cartella».
3. L'indicizzazione parte da sola, si ferma mentre qualcuno usa la chat e riprende dopo un riavvio. Il numero dei documenti cresce nella finestra.

I file vengono solo letti. Se il disco è btrfs, come quello predefinito di Fedora e Nobara, le copie di lavoro non occupano spazio; altrimenti, oltre
1 GB, Ganjalf non ne tiene. L'indice occupa spazio in più: la stima è nel documento M0, le misure vere mancano ancora.

Togliere la cartella cancella l'indice, non i file. Con l'accesso remoto acceso il pulsante per scegliere
cartelle è spento anche su questo computer: le richieste da fuori arrivano dallo stesso ingresso e non si distinguono con certezza. Spegnilo per il tempo della
scelta, oppure apri Ganjalf dal suo indirizzo di rete locale (Impostazioni, Remoto e LAN).

Una cartella per te si aggiunge nello stesso modo: progetto, Fonti, «Aggiungi cartella», o in una knowledge base.

Per le scansioni in italiano serve la lingua di Tesseract: `sudo dnf install tesseract tesseract-langpack-ita`.

## Misurare quanto trova la ricerca

Servono domande con la pagina giusta già nota, tenute fuori dalle chat: `[{"question": "…", "document": "opamp.pdf", "page": 12}]`. Poi, dalla cartella
`studio/backend` e con l'ambiente di Ganjalf attivo:

`python -m core.rag.evaluate domande.json --kb "Nome della base"`

Dice in quanti casi la pagina giusta è tra le prime cinque, per parole, per significato e insieme, e quali domande sono andate a vuoto. Va ripetuto prima e
dopo aver cambiato il modello di ricerca (Impostazioni, Conoscenza).

## Programmi per le simulazioni

`sudo dnf install ngspice iverilog ghdl gtkwave`. Non serve altro: Ganjalf li trova da solo e li esegue senza rete, dentro la cartella della chat.

## Che cosa è protetto e che cosa no

| | |
|---|---|
| Verificato | un ospite non legge i tuoi file, le tue chat o quelli di un altro ospite, né dal sito, né dal terminale, né con gli strumenti; non controlla lo schermo; non raggiunge la rete di casa né i servizi del computer |
| Da ripetere sul tuo PC | la prova degli attacchi, finora eseguita su un altro sistema Linux |
| Non protetto | mentre un ospite fa rispondere il modello, la velocità della scheda si divide tra voi; con il tunnel rapido il fornitore può leggere il traffico |

Un ospite non può riempire il disco: quando restano meno di 10 GB (un decimo, su un disco piccolo) non può aggiungere file né eseguire programmi, e ciò che ha
in corso si ferma. Tu non hai limiti. La soglia si cambia con `GANJALF_GUEST_RESERVE_GB`; 0 la toglie. L'indice delle cartelle che gli assegni non rientra in
questo limite: controlla lo spazio prima di assegnare un archivio grande.

Hai la precedenza: le tue richieste passano davanti a quelle degli ospiti, e con due o più posti in parallelo gli ospiti non occupano mai l'ultimo. Con un posto
solo aspetti che finisca la risposta in corso. Un lavoro già iniziato non viene interrotto: per quello c'è «Ferma i suoi lavori».

## Risposte segnalate

Impostazioni, Account, in fondo: **Risposte segnalate** compare quando ce n'è almeno una. Si aprono, si segnano come risolte, si scaricano tutte in un file.
Restano nella cartella `answer-reports` dei dati di Ganjalf.

Da ogni segnalazione si fa un **Caso di prova**: la domanda arriva già scritta e senza email, telefoni, codici, percorsi e nomi degli account.
Controlla che non resti qualche nome, scrivi che cosa la risposta deve dire o non deve dire, una cosa per riga, e salva. **Rifai la domanda** la fa di nuovo
al modello caricato, senza la chat di prima né i suoi documenti, e tiene l'esito di ogni volta con il modello e la versione: utile dopo un aggiornamento.
Se la domanda si capiva solo dal resto della chat, completala. Il caso scaricato non contiene chi ha segnalato né la risposta sbagliata, e si può rifare altrove:
`python -m core.agent_eval run --server … --model … --case caso.json`.

## Copie di sicurezza

Con Ganjalf spento copia la cartella dei dati (`~/.ganjalf-studio`, o quella indicata in `UNSLOTH_STUDIO_HOME`). Contiene account, chat, indici e credenziali:
conservala come una password. Per ripristinare, rimettila al suo posto con Ganjalf spento.

## Se qualcosa non va

- Impostazioni, **Log**: scegli il registro del server.
- Un documento non indicizzato riporta il motivo accanto al nome nella knowledge base.
- Dopo un aggiornamento la prima apertura può essere lenta, se l'indice va adeguato.

## Risultati della ricerca in ordine

La ricerca trova i brani per parole e per significato. Un secondo modello può poi leggere ognuno accanto alla domanda e mettere per primi quelli che rispondono.

- **Accenderlo:** Impostazioni, Generali, Documenti e RAG, «Riordina i risultati». Il modello (`bge-reranker-v2-m3`, 636 MB, Apache-2.0) si scarica da lì; Ganjalf non lo scarica mai da solo. Vale per tutti gli account.
- **Senza modello, spento o in errore:** la ricerca è quella di prima, e la riga nelle Impostazioni dice perché.
- **Scheda video:** la usa solo se c'è posto in quel momento, circa 500 MB, senza scaricare niente. La restituisce dopo un minuto o appena serve a un modello, a un'immagine o a un rendering. Se non c'è posto lavora il processore, su meno brani: ogni ricerca dura circa 10 secondi invece di uno. Succede dopo molte ore con lo stesso modello caricato; ricaricarlo libera la memoria.
- **Permessi:** legge solo ciò che la ricerca ha già trovato per quell'account.
- **Provarlo:** nella knowledge base, «Prova la ricerca» mostra le pagine trovate senza interrogare il modello della chat. Con la pagina attesa dopo « => » conta quante volte sta fra le prime cinque.
- **Dove non agisce:** nella ricerca web, nelle conversazioni passate e nei brani aggiunti da soli all'inizio di un messaggio.

`RAG_RERANK=0` lo spegne del tutto; `RAG_RERANK_MODEL` indica un altro modello, come `proprietario/repository:file.gguf` o come percorso.
