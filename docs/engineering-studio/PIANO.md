# Piano

## Architettura proposta

Nessun secondo motore, nessuna seconda chat. Tre aggiunte:

1. **`core/rag` potenziato**, per tutti: lingua, OCR, metadati, filtri, pagine come immagini, cartelle assegnate dal proprietario. La scelta della fonte
   e il controllo delle citazioni stanno qui e valgono per ogni agente.
2. **`core/engineering`**: adattatori piccoli, uno per programma, con capacità dichiarate, argomenti controllati, sandbox senza rete, tempo massimo,
   annullamento ed esito letto dai dati e non dal codice di uscita. Un solo strumento per il modello (`engineering`), offerto quando la richiesta o i
   file del progetto lo giustificano, come accade per i giochi. **Funziona per ogni account**, ognuno nella propria cartella.
3. **Controlli deterministici** (unità, ordini di grandezza, teoria contro simulazione, ERC, DRC, testbench) prima del giudizio di un revisore.

I programmi sono installati dal proprietario una volta e usati da tutti in sola lettura.

## Percorso più breve per dare la knowledge base al primo utente

L'archivio non passa da internet: arriva su un disco, il proprietario lo copia in una cartella del computer e la **assegna** all'account dell'utente.

1. Chiudere le due falle di rete (M1).
2. Cartella del computer assegnata a un account, dal browser, in sola lettura (M2a).
3. Italiano: radici delle parole, modello multilingue, OCR italiano e inglese senza limite di 20 pagine (M2a).
4. Pagina originale mostrata al modello visivo quando ci sono formule; citazioni controllate (M3a).
5. Collaudo con due browser, poi accesso.

Il caricamento riprendibile da remoto e i filtri per materia arrivano subito dopo, senza bloccare l'inizio.

## Milestone e criteri di accettazione

| Milestone | Criteri misurabili |
|---|---|
| **M1** primo utente esterno | 0 accessi riusciti nella lista dei tentativi (file, rete locale, schermo, app, API), ripetuta sul PC; due browser con due account; un lavoro sopravvive alla perdita di rete; il proprietario può fermare un lavoro altrui; guida scritta di ciò che non è protetto |
| **M2** knowledge base | 1, 5 e 20 GB indicizzati con tempi, RAM, VRAM e disco misurati; interruzione e ripresa senza rifare il lavoro; un file cambiato riletto da solo; originali identici byte per byte; cancellando la base spariscono indici e cache; almeno 40 domande italiane con pagina nota: pagina giusta fra le prime 5 almeno nell'85% dei casi, con confronto prima e dopo |
| **M3** fonti | 0 citazioni a pagine inesistenti su 40 risposte; alle domande senza risposta nei documenti viene detto; 10 formule su 10 lette dalla pagina originale o dichiarate incerte; un documento con istruzioni nascoste non cambia il comportamento |
| **Primo rilascio** | M1, M2 e M3 nelle parti necessarie, più «segnala un errore» |
| **M4** strumenti | per ogni programma: circuito a risultato noto entro l'1%, errore riconosciuto anche con codice di uscita 0, tempo massimo, annullamento, nessun file fuori dal progetto, prova con un modello vero |
| **M5** orchestrazione | l'esempio dell'amplificatore completo, dalla dispensa alla relazione, con scarto fra teoria e simulazione dichiarato; il revisore trova 5 errori su 6 inseriti apposta |
| **M6** documenti | ogni file riaperto da un altro programma prima della consegna; progetto intero scaricato e riaperto |
| **M7** interfaccia | un utente che non conosce i comandi arriva a un grafico; formule, netlist e registri ispezionabili |
| **M8** collaudo | i 20 scenari richiesti, ognuno con esito e prova |
| **M9** riscontri | una segnalazione contiene richiesta, risposta, versione e modello, resta sul computer e diventa un test |

## Rilasci

1. **R1** consultazione: M1, M2a, M3a, segnalazione degli errori.
2. **R2** archivio grande: caricamento riprendibile, materie e filtri, condivisione, immagini delle pagine in tutte le basi.
3. **R3** simulazioni: ngspice e calcolo con unità, poi Verilog e VHDL.
4. **R4** KiCad e firmware (solo compilazione).
5. **R5** progetti completi con revisione e relazione.

## Decisioni aperte

Per il proprietario:

1. **Indirizzo per l'accesso da fuori.** Il tunnel rapido cambia indirizzo a ogni avvio, non ha garanzie di servizio e non accetta richieste oltre 100 MB.
   Alternative: Tailscale (gratuito per uso personale, indirizzo stabile, cifrato da un capo all'altro, da installare sui due dispositivi) oppure un
   tunnel Cloudflare con un proprio dominio. Proposta: Tailscale.
2. **Orari e priorità.** Proposta: le richieste del proprietario passano davanti, l'indicizzazione lavora quando nessuno scrive.
3. **Spazio su disco** da riservare all'archivio e all'indice. Proposta: spazio dell'archivio più 10 GB.
4. **Internet per gli strumenti dell'ospite.** Proposta: sì verso internet, mai verso il computer o la rete di casa.
5. **KiCad** va installato dal proprietario (pacchetto di sistema o Flatpak).

Per il primo utente:

1. Quanta parte dell'archivio è scansionata, in quali lingue, e con quali materie cominciare.
2. Da quale dispositivo si collega (se solo tablet o telefono, cambia la guida).
3. Se ha il diritto di usare quel materiale così; resta comunque privato.
4. Dieci domande di prova con la pagina giusta, e qualche esercizio con la soluzione, da tenere separati dal modello.
