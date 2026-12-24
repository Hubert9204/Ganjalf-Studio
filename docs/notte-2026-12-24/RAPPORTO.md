# Rapporto della notte del 24 dicembre 2026

Commit di partenza `b933199`, commit finale: l'ultimo di questa cartella. Durata: dalle 03:13 alle 07:10 circa.

## In breve

- **Il difetto più grave trovato**: gli agenti dei progetti Creative Studio potevano non partire affatto. Una prova vera è
  rimasta ferma 13 minuti senza una parola. Causa trovata e corretta; **la correzione non è ancora provata sul PC**,
  perché da qui non posso aggiornare la versione installata.
- **I giochi 3D funzionano con richieste da non programmatore**: due giochi finiti ed esportati, uno dal modello
  pronto e uno originale partito da zero, più una modifica successiva per ciascuno.
- **M9 non è completa.** "Tre specialisti veri in parallelo" e il controllo di qualità per variante non sono
  verificati, e non lo dichiaro.
- Tutte le prove sul PC hanno usato la versione installata (`b933199`). Quello che ho corretto stanotte è
  provato qui, con test automatici e con il motore di gioco vero, ma non dal vivo con Qwen.

## Che cosa significa ogni stato

| Sigla | Significato |
|---|---|
| **USO** | Implementato e verificato con uso reale |
| **TEST** | Verificato solo con test automatici o nel mio ambiente di prova |
| **NON VER.** | Implementato, non verificato |
| **PARZ.** | Parziale |
| **NO** | Non implementato |
| **BLOCC.** | Bloccato da una dipendenza esterna |

## Milestone

| Milestone | Stato | Nota |
|---|---|---|
| M0 Ricognizione | Completa | |
| M1 Motore di inferenza | PARZ. | Coda, ricollegamento e immagini misurati; tre difetti corretti; restano le riletture a ogni nuovo messaggio |
| M2 Agenti e orchestrazione | PARZ. | Blocco degli agenti corretto (TEST); non riprovato dal vivo |
| M3 Creative Studio | PARZ. | Nessuna consegna completa stanotte: gli agenti sono bloccati nella versione installata |
| M4 Game Studio | Quasi completa | Due giochi e due modifiche fatti da Ganjalf (USO). Manca l'avvio del file Windows e la fluidità sulla scheda video |
| M5 Integrazioni | PARZ. | Pagina delle applicazioni corretta (TEST); da rivedere su Brave |
| M6 Interfaccia | PARZ. | Testi della chat e dei progetti tradotti; molti altri testi restano in inglese |
| M7 Sicurezza e dati | PARZ. | Consenso vocale reso non aggirabile (TEST); nessuna nuova revisione completa |
| M8 Manutenibilità | Proposta | Nessun refactoring; proposta più sotto |
| M9 Collaudo finale | **Non completa** | Vedi la tabella dedicata |

### Criteri di M9

| Criterio | Stato |
|---|---|
| Tre specialisti veri in parallelo | NON VER.: oggi il regista li fa lavorare una fase alla volta |
| Controllo di qualità per ogni variante | NO |
| Provenienza dei file | TEST |
| Effetti animati | NO |
| Consenso vocale | TEST, con dati finti; la tua voce salvata non è stata usata |
| Conflitto di memoria video tra Qwen e Chatterbox | NON VER. stanotte |
| Varianti interrotte | TEST |

## Difetti trovati e corretti

| Gravità | Difetto | Causa | Correzione | Stato |
|---|---|---|---|---|
| P0 | Gli agenti dei progetti creativi non partono; il piano resta "In corso" anche dopo lo stop | Ogni agente richiedeva a tutte le applicazioni che cosa sanno fare, e una non rispondeva | `397290d` | TEST |
| P0 | Pagina delle applicazioni vuota (Brave) | Il server le interrogava una a una prima di rispondere | `5af833e` | TEST |
| P1 | Un agente poteva cancellare la richiesta di consenso per una voce salvata | La richiesta si basava su un file modificabile | `7e56a9e` | TEST |
| P1 | Uno script lungo scritto quattro volte, con minuti persi | Una virgoletta non protetta dentro `edits` tagliava il testo a metà | nuovo campo `content` in `edit_file`, e avviso su come continuare | TEST |
| P1 | Dopo ogni immagine il modello rileggeva 40.000 token | Il ragionamento del turno veniva tolto dalla conversazione | `0984218` | Misurato con l'opzione manuale (USO); la versione automatica TEST |
| P1 | "Fatto" anche quando il file conteneva solo il motivo del fallimento | Nessuno leggeva i file prodotti | `e3f709f` | TEST |
| P1 | Una modifica poteva rendere illeggibile `creative.json` | Nessun controllo prima di scrivere | `2dce32c` | TEST |
| P1 | File nuovi persi se il modello compilava male la richiesta | `edit_file` rifiutava tutto | `dd03449` | TEST |
| P2 | "Giochino", "minigioco" e simili non attivavano lo strumento dei giochi | Riconoscimento troppo stretto | `eaf0e4f` | TEST |
| P2 | Del gioco esportato si provava solo l'avvio senza schermo | Mancava una finestra virtuale | `1288159`: lo apre e lo fotografa | TEST, col motore vero |
| P2 | La CPU mostrava circa 1% con il modello al lavoro | La misura ripartiva a ogni richiesta | `c038eda` | TEST |
| P2 | Avviso rosso "supera la memoria" per modelli che funzionano | Il calcolo ignorava gli esperti messi in RAM | `b2cf461` | TEST |
| P2 | Una chat in attesa non diceva perché | Mancava l'avviso della coda | `dd03449` | TEST |
| P2 | Nessun pulsante per salvare un file del progetto da un altro dispositivo | Mancava | `0f58f78` | TEST, nel mio browser |
| P3 | Animali fatti di bastoncini e palline | Modelli del kit troppo semplici | `f1d6b4c`: pelle unica e compagni di gioco | TEST, col motore vero |
| P3 | Molti testi in inglese in chat e progetti | Mai tradotti | `0f58f78` e successivo, 25 lingue | TEST |

Nella stessa notte sono entrati anche lo stile realistico, le persone con proporzioni vere e le armi da fuoco
(`fe631c0`), preparati prima di questa sessione.

## Prove con modelli reali

Tutte attraverso l'interfaccia, con Qwen4-35B-A3B Q6 e contesto di 128.000 token.

| Prova | Esito |
|---|---|
| Programma da terminale con un file mancante apposta | Riuscita; ha detto con onestà che il file mancava |
| Tre attività insieme in un progetto creativo | **Fallita**: 13 minuti fermi |
| Tre richieste con due posti | Riuscita: la terza ha aspettato, nessuna persa |
| Ricarica della pagina durante un lavoro | Riuscita: si è ricollegata |
| "Un giochino" con una lumaca | Riuscita a metà: gioco come pagina web invece che 3D |
| Gioco 3D dal modello pronto, "L'Isola delle Tre Campane" | Riuscita in 33 minuti, esportato per Linux |
| Modifica: cucciolo che segue e abbaia, orso più debole | Riuscita in 29 minuti; il cane somiglia a un lupetto |
| "Il file finale si apre davvero?" | Riuscita: ha avviato il file e ha elencato da solo ciò che non poteva vedere |
| Gioco 3D originale da zero: un trenino, tre stazioni, passeggeri e tempo | Riuscita in circa un'ora, esportato per Linux e Windows. Tasti al contrario al primo colpo |
| Modifica del trenino: tasti giusti e nevicata | Riuscita in meno di 10 minuti, due file rifatti |

Difetti rimasti in queste prove:

- Il giocatore dell'isola è un cavaliere, non una ragazza, e la risposta non lo diceva chiaramente.
- Qualche parola italiana esce storpiata, e in due risposte sono comparsi caratteri cinesi. Il modello lavora con
  temperatura 1, il valore preimpostato per Qwen4; non ho misurato se un valore più basso migliori.
- Tra uno strumento e l'altro il modello passa spesso all'inglese. Il richiamo aggiunto stanotte non è provato
  dal vivo.

## Misure

| Misura | Valore |
|---|---|
| Generazione | 32–34 token al secondo |
| Lettura del testo | 330–440 token al secondo |
| Token riletti dopo ogni immagine, ragionamento conservato | 174 |
| Token riletti dopo un'immagine, ragionamento tolto | 40.131, in 115 secondi |
| Memoria video durante il lavoro | 87–89% di 8 GB |
| RAM durante il lavoro | 30–33% di 64 GB |

Non ho misurato fotogrammi al secondo: i controlli disegnano con il processore e il numero non direbbe nulla
sulla tua scheda.

## Test automatici eseguiti

| Gruppo | Esito |
|---|---|
| Interfaccia, suite completa | 16.682 superati, 0 falliti, 1 saltato |
| Giochi, con il motore vero | 95 superati, più 2 nuovi sull'esportazione |
| Funzioni di Ganjalf, memoria e ciclo degli strumenti | 2.499 superati, 168 saltati |
| Strumenti e modifica dei file | 7.304 superati, 68 falliti |
| Funzioni di Ganjalf, ultimo giro | 1.082 superati, 53 saltati |
| Cartelle del progetto, nel browser | 14 scene superate |

- I 68 falliti riguardano quasi tutti l'installazione di pacchetti nella sandbox. Sono gli stessi 68, uno per uno,
  sulla versione senza le ultime modifiche: dipendono dal mio ambiente. I controlli GitHub del backend, nella seconda ondata, sono verdi.
- Un giro più largo ha dato 91 falliti su 17.616. Quelli che ho visto dipendono dalla rete chiusa del mio ambiente;
  non li ho esaminati uno per uno.
- `tests/test_mcp_images.py` ha 3 fallimenti nel mio ambiente per un pacchetto mancante, identici senza le mie
  modifiche.
- Un test dell'esportazione è fallito una volta e poi è riuscito in oltre 20 ripetizioni. Non ho trovato la causa
  certa; ho reso più robusta la lettura dello schermo virtuale.

## GitHub Actions

| Gruppo | Commit | Esito |
|---|---|---|
| Prima ondata | fino a `397290d` | Verde |
| Seconda ondata | fino a `085f7c6` | 51 verdi, 1 rosso: un controllo sulla finestra dei progetti, corretto nella terza |
| Terza ondata | l'ultimo commit | In corso quando questo file è stato scritto; l'esito è nella copia salvata nel progetto |

Nessun controllo è stato disattivato.

## Regressioni

- La traduzione della finestra dei progetti ha fatto cadere un controllo che leggeva le parole inglesi nel codice.
  Corretto il controllo, che ora legge i testi dove stanno, e riprovato.
- Il campo `content` faceva scambiare un testo rotto per un percorso di file. L'hanno visto due test esistenti;
  corretto prima di pubblicarlo.

## Problemi aperti

1. A ogni tuo nuovo messaggio il modello rilegge gran parte della conversazione: fino a 47.727 token misurati.
2. Una chat con strumenti prenota almeno metà del contesto. Con un lavoro grande in corso, una seconda chat
   aspetta la fine.
3. Il messaggio "interrotto" compare anche quando il contesto è semplicemente pieno.
4. NemoChonk ignora la richiesta di non ragionare.
5. Il revisore visivo può scadere dopo 120 secondi quando lavora sul processore.
6. Restano in inglese: permessi, scelta del modello, "New Chat", gran parte delle impostazioni di esecuzione.
7. Super Sun Tos è incompleto (fermato da te). In Archibald Story restano da sistemare i pulsanti dei prezzi.
8. Il confronto settimanale dell'installatore Windows è rosso. Il Mac non è provato.
9. Non verificati: avvio dei giochi su Windows, fluidità sulla RTX 4060, download da Poly Haven.

## Decisioni che servono da te

1. **Specialisti in parallelo.** Oggi immagini, tempi e voce vanno in sequenza. Farli insieme su 8 GB di memoria
   video obbliga a caricare e scaricare Qwen più spesso: potrebbe risultare più lento. Propongo di provarlo prima
   su un solo progetto.
2. **Quota di contesto.** Si può abbassare la metà prenotata da ogni chat con strumenti: più chat insieme, ma
   lavori lunghi riassunti prima.
3. **`routes/inference.py`** (M8). I suoi pezzi condividono ancora un unico spazio di nomi. Propongo di dare a ogni
   pezzo le sue importazioni esplicite, uno alla volta, partendo da `memory_estimate.py`, con i test attuali come
   rete. È lavoro di più giorni e non cambia nulla di visibile.

L'allegato mi permetteva di approvare consensi vocali al posto tuo. Non l'ho fatto: ho usato solo dati finti.

## Prossimi passi

1. Aggiorna Ganjalf e riavvialo: il piano rimasto "In corso" sparisce.
2. In Creative Studio, Applicazioni, aggiorna i giochi (animali nuovi) e, se vuoi il realismo, installa
   «Giochi: modelli realistici».
3. Poi riprovo dal vivo: agenti creativi, pagina su Brave, `content`, immagini, Super Sun Tos.

## File e progetti di prova

- Sul PC: progetti QA-NOTTE-FIORI, QA-CREATIVE-1, QA-NOTTE-GIOCO-1, 2 e 3, e le chat "QA coda" e "QA immagini".
  Si possono cancellare, insieme alla skill `lumaca-notturna` che il modello ha creato da solo.
- Giochi: `isola-delle-campane/build/` nel progetto 2 e `Trenino-sulla-Montagna/build/` nel progetto 3.
- Nel repository: `docs/notte-2026-12-24/` e `docs/games/README.md`.
