# Accendere, spegnere e aggiornare Ganjalf a distanza

Tre comandi distinti, senza parametri. Sono lo stesso file, `scripts/ganjalf-remote.sh`, installato con tre nomi in `~/.local/bin`:

| In TRIGGERcmd | Comando | Che cosa fa |
|---|---|---|
| Ganjalf Start | `ganjalf-start` | lo accende se è spento, com'era all'ultimo avvio; se è acceso non fa nulla |
| Ganjalf Stop | `ganjalf-stop` | lo spegne con ordine; se è spento non fa nulla |
| Ganjalf Update | `ganjalf-update` | lo aggiorna e lo riavvia; se è spento, o se non c'è niente di nuovo, non fa nulla |

Si installano una volta con `bash scripts/ganjalf-remote-install.sh`, che tiene una copia di ciò che c'era e aggiunge a TRIGGERcmd solo i due comandi che mancano. Con `--prova` guardano soltanto.

**Mai mentre lavora.** Stop e Update chiedono prima al server, e ancora un attimo prima del segnale, se sta facendo qualcosa: risposte, agenti, programmi avviati da una chat, immagini e video, caricamento di un modello, scaricamenti,
lettura di documenti, ricerche, compiti pianificati, conversioni, installazioni, di qualunque account. Se lavora, o se non si riesce a saperlo, rifiutano e dicono perché. L'indirizzo è `GET /api/local/activity`: risponde solo a una
richiesta diretta da questo computer e di questo utente (404 da rete di casa, tunnel, proxy, altro utente), e dice solo il tipo di lavoro, mai di chi o che cosa.

**Mai un doppione.** Start rifiuta se la porta è occupata, se un'altra unità sta partendo o se c'è già un Ganjalf su un'altra porta. Il lanciatore riceve `GANJALF_PORT_ONLY=1`: quella porta o nessuna, non prova la 8889.

**Com'era.** Il lanciatore annota in `~/.ganjalf-studio/last-launch.env` (leggibile solo dall'utente) l'indirizzo e le impostazioni `GANJALF_...` dell'ultimo avvio, tranne ciò che sembra un segreto. L'accesso dalla rete di casa scelto
nelle Impostazioni sta nel database e non cambia.

**Niente all'accensione del computer.** L'unità è temporanea: dopo un riavvio del PC Ganjalf resta spento finché qualcuno non lo accende.

## Perché il primo script falliva

Trovava il server con `ss -p`. Appena un modello usa Python o il terminale, Ganjalf si rende illeggibile agli altri processi dell'utente (`_harden_parent_against_proc_env_leak`, cioè
`PR_SET_DUMPABLE = 0`): un programma lanciato da una chat non deve poter leggere le chiavi del server. La protezione resta com'è.

Misurato con un processo vero, stesso utente, non root:

| Dopo la protezione | |
|---|---|
| Nascosti | PID in `ss -p`, `/proc/PID/environ`, `fd`, `exe`, `cwd` |
| Leggibili | `/proc/PID/cmdline`, `stat` (con l'istante di avvio), `status`, `cgroup`; il gruppo di controllo che possiede la porta (`ss --cgroup`) |
| Segnali | SIGTERM dallo stesso utente è accettato |

## Come sceglie il processo

Tutte e quattro devono concordare, altrimenti si ferma senza toccare nulla:

1. il file che Ganjalf scrive per la porta, `~/.ganjalf-studio/studio-8888-<PID>.pid`, con PID e istante di avvio;
2. lo stesso istante in `/proc/PID/stat`: un PID riusato non passa;
3. la riga di comando, che deve essere di questa installazione;
4. il gruppo di controllo che ascolta sulla porta (l'unità di `systemd --user`), che deve essere quello del processo.

Il `MainPID` dell'unità non basta: è `bash`, il lanciatore, non il server. E `systemctl --user stop` manda il segnale a tutti e due; il lanciatore lo ripete e il secondo SIGTERM fa uscire il
server di colpo. (Corretto in `scripts/ganjalf-launch.sh`: ora il server lo riceve una volta sola, anche spegnendo il computer o con Ctrl+C, e il lanciatore esce dopo di lui. Un secondo Ctrl+C lo
chiude ancora di colpo.) Lo script manda **un solo** SIGTERM, al server; non manda mai SIGKILL.

## Quale versione segue

Update resta sul ramo in cui si trova la cartella di Ganjalf: non lo cambia mai. Per passare a `main` una volta sola, dal terminale del computer:

```
cd ~/Ganjalf-Studio && git fetch origin main:main && git checkout main
```

Rifiuta, senza toccare nulla, se in quel `main` ci sono commit che non stanno su GitHub. Da lì in poi i tre comandi lavorano su `main` e non serve più il terminale.

## Che cosa fa Update

Le impostazioni si leggono, e la chiusura si aspetta, solo da un'unità `ganjalf-update-*`. Se Ganjalf è stato avviato a mano, il terminale o il servizio in cui gira non si tocca: la prima versione,
installata il 26 dicembre alle 11:32 e mai usata per aggiornare, avrebbe potuto chiuderlo. L'ha scoperto la CI.

Blocco contro due esecuzioni insieme → checkout su `main` o `engineering-studio` e pulito → `git fetch` di quel ramo → solo avanzamento diretto → identifica → non lavora → SIGTERM → aspetta la chiusura e la porta libera →
`git merge --ff-only` → nuova unità `ganjalf-update-<istante>` con le impostazioni di prima (rete di casa compresa) → controlla PID, unità, porta e `/api/health`.

| Caso | Comportamento |
|---|---|
| Nessun commit nuovo | uscita 0, non riavvia |
| Modifiche locali, altro ramo, rami divergenti, `fetch` non riuscito | rifiuta, niente cambiato |
| File assente, vecchio, o due server sulla stessa porta; porta di un'altra unità; altra unità `ganjalf-update-*` attiva | rifiuta, niente cambiato |
| Ganjalf spento | rifiuta: prima `ganjalf-start` |
| Ganjalf al lavoro, o versione che non sa dirlo | rifiuta e dice che cosa sta facendo |
| Il server non si chiude in 180 s | uscita 1, non forza, codice vecchio |
| Porta occupata da altri dopo la chiusura | uscita 1, non avvia un doppione; **Ganjalf resta spento** e lo dice |
| Il nuovo avvio fallisce | uscita 1 con le ultime righe del registro; **Ganjalf resta spento** e lo dice |
| Avvio più lento di 240 s | uscita 3: «non confermato» |

`--prova` scrive unità, `ExecStart`, `WorkingDirectory`, stato e processo che fermerebbe.

## Prove

`studio/backend/tests/test_ganjalf_remote.py`: 54 prove superate il 26 dicembre in un ambiente isolato, con `systemd --user` vero, il lanciatore vero e un **server finto** che scrive lo stesso file, si nasconde allo stesso modo ed
esce di colpo al secondo SIGTERM. Senza `systemd --user`, o da root, risultano saltate. `test_ganjalf_activity.py` e `test_ganjalf_remote_install.py`: 23 prove, sulle fonti dello stato, su chi può chiederlo e sull'installazione.
L'indirizzo dello stato è stato interrogato anche su un server vero: risponde da questo computer, 404 dalla rete, con intestazioni di proxy o tunnel, con un altro nome e da un altro utente.

**Sul computer del proprietario, 26 dicembre**, con lo script precedente, che non chiedeva se Ganjalf stesse lavorando: lanciati dal browser con TRIGGERcmd, senza parametri, almeno 60 secondi fra i comandi e nessun lavoro in corso. Prima di tutti e due il PID era
nascosto a `ss`, cioè la condizione in cui il vecchio script falliva:

| | Primo ciclo | Secondo ciclo |
|---|---|---|
| Stato prima (`Ganjalf Studio`) | `6b2fad5c72407700148d6d0d`: `80457694a`, PID nascosto | `6b2fb01dc42a5a001350b45e` e `6b2fb708f33ece0014ff3271`: `de9cad474`, PID nascosto dopo Python e terminale in un progetto di prova |
| `Ganjalf Update` | `6b2fadac04edd3001318f167`, 13:06: PID 7178, avviato a mano da un terminale | `6b2fb75ef33ece0014ff3296`, 13:47: PID 33813, unità `ganjalf-update-1798286772`, `MainPID` 33686 (il lanciatore) |
| Esito | `de9cad474`, PID 33813, sano, 11 secondi | `f7179bf66`, PID 42288, sano, 12 secondi |
| Stato dopo | `6b2fae01547b540013dce5a5` | `6b2fb7b3547b540013dce92b` |

Un terzo, alle 14:59 e ancora con il PID nascosto (`6b2fc7f972407700148d7689`), è riuscito in 9 secondi: `6b2fc85072407700148d76af`, da `f7179bf66` a `1fde71575`, PID 61001, confermato da `6b2fc8a404edd3001318fbe7`.
Un quarto, alle 15:58, con il PID visibile (`6b2fd5aca6464f0012032139`): `6b2fd604f33ece0014ff3db3`, 9 secondi, da `1fde71575` a `f47f8ebc5`, PID 74244, confermato da `6b2fd6d272407700148d7c43`.

Un quinto, alle 17:47, senza lavori in corso: `6b2fefbaf33ece0014ff47b7`, da `f47f8ebc5` a `da6fbd120`, PID 100080, confermato da `6b2ff035c42a5a001350cccd`.

**I tre comandi nuovi, sul computer del proprietario, 26 dicembre dalle 18:42**, dopo che li ha installati lui. Lanciati dal browser, senza parametri, almeno 60 secondi fra uno e l'altro:

| Comando | Situazione | Esito | Esecuzione |
|---|---|---|---|
| Stop | un modello sta scrivendo un racconto | rifiutato: «sta lavorando: risposte in corso» | `6b2ffc7dc42a5a001350d19e` |
| Update | come sopra, con due commit nuovi da installare | rifiutato, stesso motivo | `6b2ffcce04edd300131910fc` |
| Start | già acceso | «non ne avvio un altro» | `6b2ffd19a6464f0012032ed8` |
| Update | nessun lavoro | da `da6fbd120` a `7928cb2a6` in 12 secondi, PID 113788 | `6b2ffd8d04edd30013191148` |
| Stop | nessun lavoro | spento, un solo SIGTERM; la 8888 non risponde più | `6b2ffddec42a5a001350d20f` |
| Update | spento, niente di nuovo | non fa nulla, non lo accende | `6b2ffe2d547b540013dd0492` |
| Stop | già spento | «è già spento» | `6b2ffe7572407700148d8a49` |
| Start | spento | acceso in 3 secondi, PID 115092, stesso codice, stesso indirizzo | `6b2ffebe72407700148d8a5f` |

Il racconto è arrivato alla fine, intero, nonostante i tre comandi ricevuti mentre veniva scritto. Dopo l'ultimo avvio l'accesso era ancora valido e le chat al loro posto.

**Non provati dal vivo**, solo nell'ambiente isolato: un aggiornamento chiesto da spento con commit nuovi, un server che non si chiude, un avvio non riuscito, la porta occupata da altri, un aggiornamento con pacchetti da installare.
