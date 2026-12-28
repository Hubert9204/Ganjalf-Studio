# Rapporto generale

Aggiornato il 28 dicembre 2026. Dice che cosa è stato fatto sul ramo `main`, che cosa è stato provato e dove, che cosa non funziona ancora. Gli obiettivi aperti sono in [OBIETTIVI.md](OBIETTIVI.md): i codici fra parentesi (A1, C2…) rimandano lì.

Una prova non eseguita è scritta come non eseguita. Le misure dicono su che cosa sono state fatte.

## Dal merge a oggi

Il 28 dicembre alle 02:12 il ramo di Engineering Studio è entrato in `main` (`7393117`). Da quel momento si lavora direttamente su `main`.

| Che cosa | Prima | Adesso | Commit | Prova dal vivo |
|---|---|---|---|---|
| Start, Stop, Update e Status dal telefono | provati solo sul vecchio ramo | provati su `main`, compreso l'aggiornamento rifiutato a server spento | `0f2f88a` | sì |
| Impostazioni del modello dopo un cambio di account (B1) | Qwen ripartiva con 8.192 token | il browser che non le ha le chiede al server | `77efc6a` | da fare dopo l'aggiornamento |
| Rimedi per una mensola che flette (E1) | calcolo giusto, rimedi inventati | i numeri dei rimedi vengono dallo strumento | `592d1c2` | da fare |
| Documento chiesto con il nome del file (C1) | «non esiste» | trovato anche senza estensione o con il nome incompleto | `e6e7e20` | da fare |
| Ricerca web della parola «none» (C4) | cinque pagine estranee come fonti | non parte | `b727d0c` | da fare |
| Immagine chiesta in chat | Qwen diceva di non poterne fare | propone lo scambio con il modello per immagini già presente, e chiede il permesso | `33a079f` | da fare |
| Richiesta lunga attraverso Cloudflare | persa dopo circa 100 secondi di silenzio: «did not reach the server» | dopo 20 secondi il server dice che è ancora lì e alla fine dà la risposta vera | `2524201` | difetto visto dal vivo; correzione da rivedere |
| File rovinato | il messaggio mostrava all'ospite il percorso intero sul computer del proprietario | una frase chiara, nella lingua dell'interfaccia, senza percorsi | `1514fe0` | difetto visto dal vivo; correzione da rivedere |
| Strumento di ingegneria chiamato con un dato di troppo | chiamata persa: il modello ricominciava | i nomi dei dati più usati sono detti prima, una frase in più non fa perdere la chiamata, una durata senza capacità termica dà l'energia | `1514fe0`, seguente | difetti visti dal vivo; correzioni da rivedere |
| Pagina citata che non dice quella cosa (C3) | si vedeva solo se la pagina non era mai stata letta | «Controlla le fonti»: il modello rilegge, e il suo sì vale solo se le parole che riporta sono nella pagina e i numeri anche | `505759c` | da misurare su 30 frasi preparate |
| Risposta che si ripete (D10) | finiva a metà senza dirlo; senza strumenti non si fermava mai | si ferma prima, lo dice e propone di rigenerarla | `505759c` | difetto visto dal vivo; correzione da rivedere |
| PDF pesante durante l'indicizzazione (C2) | il server non rispondeva a nessuno per 15 secondi (100.000 caratteri in una pagina) o 26 (60.000 linee) | MuPDF lavora in un processo a parte, con limiti di tempo e memoria e senza i token del server: l'attesa più lunga è 0,01 secondi | `32e6d8c` | misurato in laboratorio sugli stessi due file |

## Collaudo generale attraverso Cloudflare

Fatto il 28 dicembre fra le 03:55 e le 05:40, sul PC del proprietario (RTX 4060 da 8 GB), con Qwen4-35B-A3B a 128.000 token. Due sessioni separate: il proprietario su localhost, un account ospite di prova attraverso il tunnel. La LAN era spenta e non è stata provata.

| Voce | localhost | LAN | tunnel |
|---|---|---|---|
| Pagina di accesso, nessuna sessione ereditata | sì | non provata | sì |
| Dati degli altri account | | non provata | non visibili: chat, progetti, token, sezioni di amministrazione |
| 225 pagine del server senza parametri, chieste senza accesso | | non provata | 217 chiedono l'accesso, 3 non esistono, 5 aperte apposta (stato, salute, pagina iniziale, programma per i dispositivi) |
| Chat con strumenti, pagina ricaricata a metà | sì | non provata | sì, nessuna parola persa |
| Due risposte insieme, proprietario e ospite | 16–24 token/s | non provata | circa 24 token/s |
| Ospite con due richieste lunghe, il proprietario ne fa una | risposta in circa 25 secondi | | la seconda dell'ospite resta in coda, e lo dice |
| Stessa chat in due schede | | non provata | sì, stesso testo alla fine |
| File caricati (PDF e CSV), domanda che li usa tutti e due | | non provata | sì: 95,7 settimane, giusto |
| File da 105 MB | | non provata | il server lo riceve (contenuto non confrontato); oltre non provato |
| File prodotto e scaricato (Excel, 7 KB) | | non provata | sì, controllato all'arrivo |
| Modalità Piano | | non provata | sì: propone, chiede, poi esegue |
| Progetto creato dall'ospite | | non provata | sì |
| Sei domande di tutti i giorni (sotto) | | non provata | sei risposte utili su sei |
| Immagini | sì | non provata | sì a GPU libera (meno di 20 secondi); persa se la GPU era occupata, corretto |
| Isolamento: cartelle del proprietario | | | rifiutate |
| Voce, video, telecamera, microfono | non provati | non provati | non provati |

**Le sei domande**, scritte come le scriverebbe chiunque: una mensola che regge un peso, quanto costa tenere acceso il computer, un armadietto che scalda, una stanza da riscaldare con una stufetta, un LED bruciato, un supporto da stampare in 3D. I conti ricontrollati a mano tornano. Due difetti restano: la nota di montaggio del supporto descriveva un aggancio che il pezzo non ha, e lo schema del LED si contraddiceva sulla polarità nella stessa riga.

## Difetti trovati e non ancora chiusi

- **Una risposta lunga si è rotta** (D9): Qwen ha scritto «in quattroAI_AI_AI…», si è scusato da solo, ha ricominciato tre volte ed è caduto nello stesso punto; la protezione dalle ripetizioni ha poi chiuso la risposta a metà.
- **Il modello del proprietario viene tolto senza dirlo** quando un ospite genera un'immagine a GPU ferma (A4).
- «Starting…» non dice che si sta aspettando il proprio turno.
- Parole inglesi o storpiate nelle risposte in italiano: una o due ogni risposta lunga (D9).
- Le pagine Immagini e Video, l'avviso di caricamento del modello e alcune frasi dei progetti sono ancora in inglese (H1).
- Ragionamenti lunghi sulla geometria: quasi tre minuti prima di scrivere il pezzo 3D.

## Prove automatiche

Lo stato di ogni controllo è quello di GitHub sul commit indicato, non un riassunto a memoria: vedere la sezione «Controlli» in fondo.

## Interventi del proprietario

1. Dopo ogni riavvio l'indirizzo del tunnel cambia e l'account di prova deve rientrare: solo il proprietario può scrivere la password.
2. Le scelte ancora aperte sono in fondo a [OBIETTIVI.md](OBIETTIVI.md).

## Controlli

Da completare alla fine del ciclo.
