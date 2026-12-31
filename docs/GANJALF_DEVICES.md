# Rete locale, più dispositivi e file sui client

Come Ganjalf si usa da più dispositivi della rete di casa, e come un progetto può avere i file su un computer diverso da quello che esegue il motore.

- [In breve](#in-breve)
- [Audit: cosa c'era e cosa mancava](#audit-cosa-cera-e-cosa-mancava)
- [Accesso da ogni indirizzo](#accesso-da-ogni-indirizzo)
- [Aggiornamenti in tempo reale](#aggiornamenti-in-tempo-reale)
- [Telefono, tablet e TV](#telefono-tablet-e-tv)
- [Più utenti](#più-utenti)
- [Progetti su un dispositivo](#progetti-su-un-dispositivo)
- [Sicurezza](#sicurezza)
- [Test](#test)
- [Variabili e limiti](#variabili-e-limiti)

## In breve

1. Sul PC di Ganjalf: *Impostazioni > Remoto e LAN*, attiva l'accesso dalla rete locale (e l'avvio automatico, se lo vuoi sempre).
2. Da telefono, tablet, portatile o TV apri l'indirizzo mostrato (`http://192.168.1.X:8888`) e accedi. Non serve altro.
3. Solo se i file di un progetto devono stare sul tuo computer: creando il progetto scegli *Su un tuo dispositivo* e poi *Scegli o crea una cartella su questo computer*. Con Chrome o Edge, da un indirizzo https (l'accesso remoto) o dal PC di Ganjalf, non serve installare niente. Negli altri casi: *Impostazioni > Dispositivi > Aggiungi un dispositivo*, ed esegui lì il comando mostrato.

## Audit: cosa c'era e cosa mancava

| Ambito | C'era | Mancava |
|---|---|---|
| Accesso LAN | un listener separato sugli indirizzi privati, con accesso obbligatorio; lo stesso account e gli stessi dati da ogni indirizzo | con la LAN attiva, scelta delle cartelle del server, MCP locali e uso del computer si spegnevano o funzionavano solo da 127.0.0.1 |
| Chat | le risposte continuano senza client; ogni client segue lo stesso flusso con un cursore, quindi riprende senza perdere o ripetere testo | le modifiche fatte altrove si scoprivano ogni 2,5 secondi; piani e lavori ogni 2-30 |
| Conferme dei tool | la scheda nella chat, il primo che risponde decide | si vedevano solo aprendo quella chat |
| Utenti | account separati gestiti dal proprietario; ognuno ha database, cartelle e lavori suoi | nulla di essenziale: non è stato riscritto |
| File | solo sul computer di Ganjalf | file su un client |
| TV e browser vecchi | pagina bianca | una vista che funzioni lì |

## Accesso da ogni indirizzo

`127.0.0.1`, `localhost` e `192.168.1.X` portano allo stesso server: stesso login, stessi dati, stesse funzioni. Il proprietario che ha fatto l'accesso può dalla rete locale quello che può dal PC, comprese la scelta di una cartella del server, i server MCP locali e l'uso del computer.

Resta una distinzione voluta, tra rete locale e Internet. Con *Accesso remoto* (un tunnel) quelle tre funzioni si spengono per tutti, da qualunque indirizzo. Il controllo guarda la connessione vera (i due capi del socket), mai le intestazioni inviate dal client. Con l'avvio `GANJALF_HOST=0.0.0.0` il server ascolta anche su eventuali indirizzi pubblici del computer: MCP locali e uso del computer restano spenti da tutti gli indirizzi. Per una rete di casa è meglio *Impostazioni > Remoto e LAN*, che usa solo indirizzi privati.

`GANJALF_LAN_OWNER=0` torna al comportamento prudente di prima.

Il microfono in Chrome e Safari richiede HTTPS quando l'indirizzo non è quello locale: è una regola del browser. Il server accetta un certificato con `--ssl-certfile` e `--ssl-keyfile`.

## Aggiornamenti in tempo reale

Ogni pagina visibile tiene aperta una richiesta a `GET /api/live`. Il server risponde appena qualcosa cambia per quell'account, altrimenti dopo 25 secondi. La risposta non contiene eventi ma un valore per argomento (`chats`, `projects`, `work`, `devices`, `approvals`, `running`): la pagina rilegge gli argomenti il cui valore è cambiato.

- **Niente perso, niente doppio.** Dopo un'interruzione si confrontano valori, non messaggi: se qualcosa è cambiato nel frattempo si rilegge una volta, altrimenti no.
- **Ordine.** Lo decide il database; i client leggono sempre lo stato, non lo ricostruiscono.
- **Permessi.** Ogni account legge solo i propri valori.
- **Compatibilità.** È una normale richiesta HTTP: niente WebSocket da far passare da proxy o TV. Se fallisce, restano le letture periodiche di prima.
- **Il testo delle risposte** non passa da qui: usa il flusso con cursore che esisteva già.

Le conferme in attesa compaiono su ogni pagina e dispositivo dell'account, con un avviso che porta a *Lavori*, dove si vede tutto ciò che il tool farebbe e si risponde.

## Telefono, tablet e TV

Telefono e tablet usano l'interfaccia completa. I browser che non possono eseguirla (quelli di molte Smart TV) vengono portati da soli a `/lite.html`: caratteri grandi, si usa con le frecce del telecomando, mostra conferme da dare, lavori in corso, piani con le attività e il risultato, chat recenti con la risposta mentre viene scritta, e può fermare una risposta. Non invia messaggi e non cambia impostazioni. La si può aprire anche a mano da qualsiasi browser.

## Più utenti

*Impostazioni > Account* (solo proprietario): crea un account e consegna il codice di primo accesso; l'utente sceglie la sua password. Ogni account ha chat, progetti, file, piani, processi, conferme e dispositivi propri. Il proprietario gestisce gli account ma non vede le chat degli altri. Disattivare un account ferma i suoi lavori e scollega i suoi dispositivi.

Due accessi dello stesso account sullo stesso progetto vedono le stesse cose. Due tool che lavorano insieme su un progetto che sta su un dispositivo passano dallo stesso scambio, uno alla volta.

## Progetti su un dispositivo

### Soluzioni confrontate

| Soluzione | Esito |
|---|---|
| API del browser per i file locali | solo Chrome e Edge, solo HTTPS, solo con una pagina aperta: all'inizio scartata. **Dal 31 dicembre è la prima strada offerta dove c'è**, su richiesta del proprietario: chi arriva da fuori non deve installare un programma per lavorare su una sua cartella |
| Cartelle di rete (SMB, NFS, SSHFS) | da configurare a mano su ogni sistema, credenziali sul server, nessun controllo di Ganjalf su cosa viene toccato: scartata. Chi ne ha già una montata può sceglierla come cartella del server |
| Eseguire anche i comandi sul client | un accesso completo al client per ogni errore del modello: scartata |
| **Un programma sul client che gestisce solo i file** | per tutti gli altri casi, e per chi vuole il collegamento anche a browser chiuso: stessa funzione su Linux, macOS e Windows, cartelle autorizzate sul client, nessun comando |

### Come funziona

```
PC di Ganjalf                                          Portatile
motore, agenti, tool, revisore                         ganjalf-device.py
        │                                                     │
copia di lavoro del progetto  ◄── prima di ogni tool ──  cartella autorizzata
        │                     ──── dopo ogni tool ────►       │
        └──────────── richieste aperte dal portatile ─────────┘
```

Il programma è un solo file Python senza dipendenze, scaricato da Ganjalf. È lui che chiama il server: sul client non si apre nessuna porta. Prima di ogni tool Ganjalf porta nella copia di lavoro ciò che è cambiato sul dispositivo; dopo il tool scrive sul dispositivo ciò che il tool ha cambiato. Per l'agente è una cartella qualunque, perciò tool, Git, piani, revisore e processi in background funzionano senza modifiche. Comandi e test girano sul PC di Ganjalf.

- **Solo le differenze.** Si confrontano dimensione, data e contenuto; viaggiano i file cambiati.
- **Modifiche da entrambe le parti.** Vince la versione sul dispositivo e l'agente viene avvisato che la sua non è stata salvata.
- **Cosa resta fuori.** `node_modules`, ambienti virtuali, cache, le librerie e le impostazioni dei programmi che girano sul PC di Ganjalf, collegamenti, file oltre 100 MB e ciò che elenca un file `.ganjalfignore` nella cartella.
- **Dispositivo assente.** Il tool non parte e lo dice. Se il collegamento cade durante un tool, il lavoro resta nella copia e arriva quando il dispositivo torna, anche dopo un riavvio del server. Nel frattempo nulla viene dato per fatto: un'attività di un piano resta *non completata* e il piano si può riprendere.
- **Spostare il progetto.** Dalla pagina del progetto si passa dal server al dispositivo e viceversa. Se entrambi hanno già file diversi, Ganjalf rifiuta e chiede una cartella vuota.

Il piano registra su quale dispositivo e cartella ha lavorato; *Lavori* lo mostra.

**Il programma non si aggiorna da solo.** Resta com'era quando l'hai scaricato, anche dopo un aggiornamento di Ganjalf. Se è di una versione diversa, *Impostazioni → Dispositivi* lo dice e dà il file da mettere al posto del vecchio; il collegamento e le cartelle restano. La versione 1.0, fino al 31 dicembre 2026, può coprire un salvataggio fatto mentre Ganjalf cambia lo stesso file: va sostituita.

### Una cartella aperta dal browser

La pagina fa quello che fa il programma, con lo stesso scambio firmato: per il server è un dispositivo come gli altri («Chrome · Windows»). Cambia solo chi risponde.

- **La cartella** si sceglie, o si crea, nella finestra del sistema. L'utente la riempie dal suo gestore di file: Ganjalf la rilegge prima di ogni strumento e ci scrive dopo.
- **Finché una pagina di Ganjalf è aperta** in quel browser, su qualunque schermata. Se ce ne sono più d'una risponde una sola; chiusa quella, continua un'altra. Senza pagine aperte il dispositivo risulta assente, e gli strumenti lo dicono invece di lavorare su una copia vecchia.
- **L'indirizzo conta.** Il browser lega la cartella all'indirizzo della pagina. Con l'accesso remoto temporaneo l'indirizzo cambia a ogni avvio: i file restano dove sono, ma la cartella va scelta di nuovo, e per un progetto che la usava si passa prima da *Sposta senza il dispositivo*. Con un indirizzo fisso non succede.
- **Dopo aver chiuso il browser** il permesso può scadere: la pagina del progetto mostra *Riapri la cartella*. È una regola del browser.
- **Ciò che viene sostituito o eliminato** resta sette giorni in `.ganjalf-trash`, dentro la cartella stessa: la pagina non può scrivere altrove. Non fa parte del progetto e Git non lo vede. Vedi [Le versioni di prima](#le-versioni-di-prima).
- **La chiave del dispositivo** sta nel browser, separata per account, e nemmeno la pagina può leggerla: può solo usarla per firmare. All'uscita dall'account il collegamento si chiude.
- **Il diritto di esecuzione** di un file la pagina non lo conosce: non lo cambia apposta, ma un programma riscritto da Ganjalf può doverlo riavere.
- **Brave** ha questa funzione ma la tiene spenta: `brave://flags/#file-system-access-api`. Firefox e Safari non ce l'hanno.

### Se tu e Ganjalf cambiate lo stesso file

Vince la tua versione, e l'agente viene avvisato che la sua non è stata salvata. Quanto è forte questa promessa dipende da chi scrive nella cartella:

| | Programma | Pagina del browser | Cartella sul PC di Ganjalf |
|---|---|---|---|
| Chi confronta prima di scrivere | sì, sul contenuto | sì, sul contenuto | nessuno: gli strumenti scrivono direttamente nei file, come qualunque programma |
| Tu salvi mentre Ganjalf sostituisce il file | la tua versione resta, in qualunque istante | resta, **tranne in un momento**: fra l'ultimo controllo e quando il browser mette al suo posto il file nuovo. Un salvataggio caduto proprio lì va perso, e nel cestino c'è la versione precedente | vince chi salva per ultimo |
| Perché | il file viene prima tolto dal suo nome, in un solo passo del sistema, e solo dopo si guarda che cosa contiene | il browser non offre quel passo, né una scrittura «solo se il file è ancora lo stesso» | |
| Stessa dimensione e stessa data, contenuto diverso | se ne accorge subito | se ne accorge sempre prima di scrivere; nel confronto periodico rilegge 16 MB alla volta, quindi in un progetto grande può volerci qualche giro | |
| Interruzione a metà di una scrittura | il file vecchio o quello nuovo, mai mezzo; ciò che era da parte torna al suo posto al riavvio | il file vecchio o quello nuovo. Se era un file **nuovo** può restare vuoto con il suo nome: vedi sotto | dipende dallo strumento |
| Quando lavora | finché il programma è acceso | finché una pagina di Ganjalf è aperta in quel browser | sempre |
| Cambiare solo maiuscole e minuscole di un nome, su Windows e macOS | sì | no: il file resta com'era e l'agente lo sa | sì |
| Diritto di esecuzione dei file | mantenuto | non visibile alla pagina | mantenuto |
| Se la stessa cartella è aperta sia dal programma sia dal browser | chi arriva secondo trova il file cambiato e non ci scrive sopra | lo stesso | |

**Un file vuoto rimasto a metà.** Per creare un file il browser ne mette prima uno vuoto con quel nome. Se la pagina viene chiusa proprio lì, il file vuoto resta. La pagina annota l'istante esatto di quello che ha creato lei, e si comporta così:

- è il suo: lo **riempie** al giro dopo, se serve ancora. Non lo elimina mai, nemmeno in questo caso;
- la data è un'altra: è tuo, e vale come ogni tuo file, anche se è vuoto;
- non si può dire (la pagina è stata chiusa prima di vederne la data, e il file è di quei secondi): resta com'è, Ganjalf non ci scrive, e *Confronta ora* lo segnala.

Un editor che tiene aperto un file e continua a scriverci mentre Ganjalf lo sostituisce: con il programma quello che ha scritto finisce nel cestino; con la pagina può andare perso. Quasi tutti gli editor salvano invece con un file nuovo, e vale la tabella.

**Quanto essere prudenti nel browser** è una scelta ancora aperta (A21 in `OBIETTIVI.md`). Nessuna delle strade chiude quel momento del tutto, tranne le ultime due:

| Strada | Che cosa si guadagna | Che cosa costa |
|---|---|---|
| Com'è ora: ricontrolla e sostituisce | si lavora senza interruzioni; il momento aperto è molto breve | un salvataggio caduto proprio lì va perso |
| Chiedere prima di sostituire o eliminare, cartella per cartella | sei tu a dire quando non stai salvando | una conferma a ogni giro di modifiche; il momento resta, ma quando non ci lavori |
| Solo aggiungere: la versione di Ganjalf arriva accanto, con un altro nome | niente di tuo viene mai toccato | programmi, prove e Git continuano a vedere i file vecchi finché non li scambi a mano |
| Il programma al posto della pagina | la promessa intera, in qualunque istante | va installato |

### Le versioni di prima

Prima di sostituire o eliminare un file, Ganjalf ne tiene una copia per **sette giorni**, mai di meno. Le copie hanno 1 GB di spazio: quando è pieno Ganjalf **smette di sostituire ed eliminare** invece di buttare le più vecchie. L'agente dice quali file non ha potuto salvare e la pagina del progetto spiega come fare posto; poi riprova da sola. I file nuovi continuano ad arrivare.

- Pagina del browser: `.ganjalf-trash` nella cartella che hai scelto.
- Programma: il cestino indicato da `status`. `GANJALF_DEVICE_TRASH_GB` ne cambia la dimensione.
- Non vengono copiati i file interni di Git, che ha la sua storia.
- Non c'è un cestino per i progetti che stanno sul PC di Ganjalf.

### Che cosa non è un progetto in una cartella tua

- **Fonti e Libreria** copiano i documenti in Ganjalf per cercarci dentro: cambiarli nella cartella di partenza non cambia quelle copie.
- **«Copia una cartella da questo dispositivo»** porta i file nel progetto una volta sola; da lì in poi sono due cose separate.
- **«Su un tuo dispositivo»** è l'unica in cui i file restano i tuoi, e quello che ci metti lo vede anche Ganjalf.

### Comandi sul dispositivo

```
python3 ganjalf-device.py                  si ricollega
python3 ganjalf-device.py allow CARTELLA   autorizza un'altra cartella
python3 ganjalf-device.py deny CARTELLA    toglie l'autorizzazione, da subito
python3 ganjalf-device.py status           stato e cartelle
python3 ganjalf-device.py log              ultime operazioni eseguite
python3 ganjalf-device.py autostart on     avvio insieme alla sessione
python3 ganjalf-device.py forget           dimentica Ganjalf; i file restano
```

## Sicurezza

| Requisito | Come |
|---|---|
| Autorizzazione esplicita | le cartelle si scelgono sul dispositivo, mai dal server; home intera, cartelle di sistema e di impostazioni sono rifiutate |
| Solo nelle cartelle autorizzate | controllo fatto dal dispositivo a ogni operazione; una cartella tolta si chiude subito |
| Path traversal e collegamenti | percorsi validati da entrambi i lati; si apre un livello alla volta senza seguire collegamenti (`O_NOFOLLOW`) |
| Autenticazione del dispositivo | codice monouso di 160 bit valido 10 minuti e 5 tentativi; la chiave si ricava dal codice e non viaggia mai |
| Validazione delle operazioni | ogni messaggio è firmato (HMAC-SHA256) nei due sensi, con numerazione: falsi e ripetuti sono rifiutati |
| Revoca | *Rimuovi* in Ganjalf o `forget` sul dispositivo; effetto immediato |
| Registro | `log.jsonl` sul dispositivo: letture, scritture, rifiuti. Nessuna chiave e nessun contenuto |
| Operazioni distruttive | eliminare più di 25 file e più di metà del progetto aspetta la tua conferma, legata al numero mostrato; ciò che viene sostituito o eliminato resta 7 giorni nel cestino, e se non c'è posto per la copia non viene toccato |
| Nessun comando, nessun hook | il programma non esegue nulla; hook e configurazione di Git non vengono mai scritti |
| Chiavi a riposo | cifrate nel database del server; leggibili solo dall'utente sul dispositivo |

**Su HTTP semplice la rete locale può leggere il traffico**, come per il resto di Ganjalf: le firme impediscono di falsificare le operazioni sui file, non di leggerle. Il programma si scarica sullo stesso canale: la finestra mostra il suo SHA-256. Su una rete che non è solo tua usa HTTPS; con un certificato fatto in casa passa `--fingerprint SHA256` a `connect`.

## Test

### Automatici

`studio/backend/tests/test_ganjalf_devices.py` usa il programma vero, in un processo separato, su connessioni HTTP vere. `test_ganjalf_device_races.py` e `own-folder-races.test.ts` fanno salvare l'utente, e cadere il programma o la pagina, prima di ogni singolo passo di una scrittura, di una cancellazione e di uno spostamento. `test_ganjalf_own_folder.py` ripete le stesse prove con il codice della pagina al posto del programma, e `tests/studio/playwright_own_folder.py` apre la pagina vera in un browser vero: di finto c'è solo la finestra per scegliere la cartella. Gli altri: `test_ganjalf_live.py`, `test_project_server_folder.py`, `test_computer_use.py`, `multi_account/` (ogni rotta nuova provata con cinque tipi di utente) e, nell'interfaccia, `live-channel`, `device-connect-command`, `lite-page`.

### Prova completa su una sola macchina

Server completo, tre browser Chromium distinti, il programma del dispositivo in un processo con una sua cartella home, indirizzo `192.168.1.50`. Di finto c'era solo il testo del modello.

| # | Prova | Esito |
|---|---|---|
| 1-3 | accesso da 127.0.0.1, localhost, 192.168.1.X | riuscito, stesse funzioni disponibili |
| 4-5 | PC e telefono (schermo da 390 px) insieme, terzo browser da tablet | riuscito |
| 6 | comandi da più client | messaggio dal PC, conferma dal telefono o dalla vista TV, arresto dalla vista TV |
| 7 | aggiornamenti su tutti i client | nuovo messaggio dopo circa 1 s, poi stesso testo su tutti e tre; conferma visibile dopo 1,3 s |
| 8 | connessione del telefono tagliata per 4 s durante una risposta, PC chiuso | la risposta continua, il telefono la riceve intera, in ordine e senza doppioni |
| 9 | progetto sul server | invariato (test esistenti) |
| 10-11 | progetto sul secondo computer, file scritto dall'agente | sul dispositivo 0,4 s dopo la conferma |
| 12 | stesso progetto aperto da due client | stesso stato su entrambi |
| 13 | programma del dispositivo fermato | segnalato su tutti i client; nessun tool parte; si riprende al ritorno |
| 14 | revoca | automatico: escluso subito e per sempre |
| 15 | due utenti | automatico e sul server completo: nessun dato dell'altro, 404 sugli id altrui |

### Da provare su dispositivi reali

Non si possono dichiarare superate da qui:

- telefono, tablet e TV veri: touch, tastiera a schermo, telecomando, browser di quella TV;
- un portatile vero sul Wi-Fi: sospensione e risveglio, cambio di rete, velocità con un progetto grande;
- il programma del dispositivo su **Windows** e **macOS**: il codice li prevede, è stato eseguito solo su Linux;
- un piano lungo con il modello vero su un progetto che sta sul portatile.

## Variabili e limiti

| Variabile | Effetto |
|---|---|
| `GANJALF_LAN_OWNER=0` | dalla rete locale niente scelta di cartelle del server, e con la LAN attiva niente MCP locali e uso del computer |
| `GANJALF_DEVICE_MAX_GB` | dimensione massima di un progetto su un dispositivo (predefinito 4) |
| `GANJALF_DEVICE_HOME` | sul dispositivo: dove il programma tiene configurazione, registro e cestino |

- Serve Python 3.9 o successivo sul dispositivo. Telefoni e TV non possono ospitare i file di un progetto.
- Al massimo 60.000 file e cartelle per progetto, 100 MB per file.
- Ambienti e dipendenze (`node_modules`, `venv`) si installano nella copia sul PC di Ganjalf, non sul dispositivo.
- La vista `/lite.html` è in italiano e in inglese.
