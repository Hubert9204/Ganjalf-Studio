# 24 dicembre 2026, giorno: stato dei lavori

Seguito di `docs/notte-2026-12-24/RAPPORTO.md`. Versione installata sul PC durante le prove: `cf97dc4`.
Ultimo commit pubblicato: vedi `git log`; il rapporto conclusivo sostituirà questo file.

## Verificato dal vivo (attraverso Ganjalf)

| Cosa | Prima | Adesso |
|---|---|---|
| Agenti di Creative Studio | fermi 13 minuti | circa 5 minuti, `creative.json` valido |
| Pagina delle applicazioni | vuota | circa 1 secondo |
| Contesto riletto dopo un'immagine | circa 40.000 token | 111 token |
| Contesto riletto dopo un gruppo di immagini e voci | non misurato | 1.582 token |
| Piano creativo rimasto appeso | «in esecuzione» | «Piano interrotto» |
| Film senza voce (QA-M9-LIBRERIA) e con voce in verticale (QA-M9-LIBRERIA-2) | - | consegnati, controllo qualità superato |

## Caratteri cinesi e parole storpiate

Stessa richiesta (40 schede in italiano, circa 10.000 token), stesso modello UD-Q6_K_XL, top p 0,95, top k 20.

| Prova | Temperatura | Min p | Cache KV | Correttivo | Inserti cinesi | Altro |
|---|---|---|---|---|---|---|
| A | 1 | 0 | q8_0 | no | 3 | circa 15 parole storpiate o incollate |
| B | 1 | 0,05 | q8_0 | no | 2 | circa 20 parole straniere o storpiate |
| C | 0,6 | 0 | q8_0 | no | 1 | circa 12, coda in inglese |
| D | 1 | 0 | f16 | no | circa 20 | una parola ripetuta 34 volte |
| E | 1 | 0 | q8_0 | sì | 0 | «coloriverde» e simili, a catena dalla scheda 13 |
| F | 0,7 | 0 | q8_0 | sì | 0 | autocorrezioni a voce alta dalla scheda 9 |

Una prova per riga: bastano per il cinese (4 su 4 contro 0 su 2), non per scegliere una temperatura. I conteggi
delle parole storpiate sono fatti leggendo, quindi approssimativi. La causa è nei pesi del modello
(QwenLM/Qwen4#15); la cache compressa non c'entra. Il correttivo è di LPFchan (Apache 2.0, 18 MB).

## Da verificare dopo il prossimo aggiornamento

Revisione delle varianti e inquadratura che segue il soggetto; didascalie a capo; sfondo sfocato al posto delle
bande nere; storyboard rimandato indietro se cambia le parole dell'utente; un solo ricaricamento del modello per
gruppo di generazioni; messaggio successivo senza rilettura; prenotazione dinamica del contesto; revisore dei
giochi; correttivo linguistico caricato da solo.

## Test falliti, classificati

| Gruppo | Causa dimostrata | Tipo |
|---|---|---|
| 62 dei 68 | manca `pip` nell'ambiente di prova | dipendenza mancante |
| 4 dei 68 | il Python della macchina ha un proprio `sitecustomize` | difetto del test, corretto |
| 2 dei 68 e `kv_budget` | servono più di 2 processori | difetto del test, corretto |
| 3 immagini MCP e visione lato client | mancavano `peft` e `accelerate` | dipendenza mancante |
| `no_proxy`, cache GGUF | nomi dei proxy in minuscolo | difetto del test, corretto |
| Permessi AMD, `/proc`, svuotamento della cache | prove eseguite come root (come utente normale passano le ultime due) | ambiente |
| `mlx` a revisione fissa, credenziali per ambito, Hub | le mie prove forzavano `HF_HUB_OFFLINE=1` | ambiente (mio) |
| Schede degli strumenti nel browser | clic perso mentre la scheda vicina si apre | intermittente, difetto del test, corretto |
| Anteprima «occupata» | richiesta lasciata aperta da un altro test | difetto del test, corretto |

## Separazione di `routes/inference.py`

`memory_estimate` è un modulo vero (`routes/memory_estimate.py`): importazioni esplicite, sei richieste a
`routes.inference` dichiarate in testa. I test hanno trovato un'importazione persa durante il taglio, corretta.

## Due specialisti che generano a turno (14:15, corretto in 4113f39, da riprovare dal vivo)

Prova "prima" su cf97dc4, progetto QA-SPECIALISTI-PRIMA (film di 25 s, 6 scene). Grafica e montaggio hanno
lavorato insieme circa 72 s su 2 posti di 2; poi è partita la voce mentre la grafica generava. Dopo 267 s il piano
si è fermato con 1 attività su 3. Sequenza dal registro:

| Ora (UTC) | Evento |
|---|---|
| 13:14:27 – 13:16:28 | tre immagini, chat ricaricata dopo ognuna (6,4–6,9 s) |
| 13:17:08 – 13:17:27 | quarta immagine |
| 13:17:27 | parte la voce, subito dopo, con la chat ancora fuori |
| 13:17:35 | la voce finisce e resta al posto della chat; il ricaricamento della chat trova un modello e non carica niente |
| 13:17:35 | il turno chiede a un indirizzo senza porta: "An internal error occurred" |

Correzioni: il posto della chat viene liberato e il caricamento ritentato; un turno aspetta la chat messa da parte;
l'ultima chiamata di un messaggio aspetta la chat caricata, non l'inizio del caricamento (corsa trovata da un test
intermittente). Prove automatiche: `tests/test_ganjalf_gpu_coordinator.py`.
