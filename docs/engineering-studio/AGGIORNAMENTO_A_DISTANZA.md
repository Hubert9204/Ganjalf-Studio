# Aggiornamento a distanza

`scripts/ganjalf-remote-update.sh` sostituisce lo script locale `~/.local/bin/ganjalf-update`, quello che TRIGGERcmd esegue con `Ganjalf Update`. La configurazione di TRIGGERcmd non cambia.

## Perché il primo falliva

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

## Che cosa fa

Le impostazioni si leggono, e la chiusura si aspetta, solo da un'unità `ganjalf-update-*`. Se Ganjalf è stato avviato a mano, il terminale o il servizio in cui gira non si tocca: la prima versione,
installata il 26 dicembre alle 11:32 e mai usata per aggiornare, avrebbe potuto chiuderlo. L'ha scoperto la CI.

Blocco contro due esecuzioni insieme → checkout sul ramo giusto e pulito → `git fetch` → solo avanzamento diretto → identifica → SIGTERM → aspetta la chiusura e la porta libera →
`git merge --ff-only` → nuova unità `ganjalf-update-<istante>` con le impostazioni di prima (rete di casa compresa) → controlla PID, unità, porta e `/api/health`.

| Caso | Comportamento |
|---|---|
| Nessun commit nuovo | uscita 0, non riavvia |
| Modifiche locali, altro ramo, rami divergenti, `fetch` non riuscito | rifiuta, niente cambiato |
| File assente, vecchio, o due server sulla stessa porta; porta di un'altra unità; altra unità `ganjalf-update-*` attiva | rifiuta, niente cambiato |
| Ganjalf spento | rifiuta: non lo accende |
| Il server non si chiude in 180 s | uscita 1, non forza, codice vecchio |
| Porta occupata da altri dopo la chiusura | uscita 1, non avvia un doppione; **Ganjalf resta spento** e lo dice |
| Il nuovo avvio fallisce | uscita 1 con le ultime righe del registro; **Ganjalf resta spento** e lo dice |
| Avvio più lento di 240 s | uscita 3: «non confermato» |

`ganjalf-update --prova` guarda soltanto: scrive unità, `ExecStart`, `WorkingDirectory`, stato e processo che fermerebbe.

## Prove

`studio/backend/tests/test_ganjalf_remote_update.py`: 24 prove superate il 26 dicembre in un ambiente isolato, con `systemd --user` vero, il lanciatore vero e un **server finto** che scrive lo stesso
file, si nasconde allo stesso modo ed esce di colpo al secondo SIGTERM. Fra queste, due aggiornamenti di seguito con il secondo dopo che la protezione ha nascosto il PID; le ultime cinque sulla chiusura del lanciatore. Senza `systemd --user`, o da
root, le prove risultano saltate.

**Sul computer del proprietario, 26 dicembre**, lanciati dal browser con TRIGGERcmd, senza parametri, almeno 60 secondi fra i comandi e nessun lavoro in corso. Prima di tutti e due il PID era
nascosto a `ss`, cioè la condizione in cui il vecchio script falliva:

| | Primo ciclo | Secondo ciclo |
|---|---|---|
| Stato prima (`Ganjalf Studio`) | `6b2fad5c72407700148d6d0d`: `80457694a`, PID nascosto | `6b2fb01dc42a5a001350b45e` e `6b2fb708f33ece0014ff3271`: `de9cad474`, PID nascosto dopo Python e terminale in un progetto di prova |
| `Ganjalf Update` | `6b2fadac04edd3001318f167`, 13:06: PID 7178, avviato a mano da un terminale | `6b2fb75ef33ece0014ff3296`, 13:47: PID 33813, unità `ganjalf-update-1798286772`, `MainPID` 33686 (il lanciatore) |
| Esito | `de9cad474`, PID 33813, sano, 11 secondi | `f7179bf66`, PID 42288, sano, 12 secondi |
| Stato dopo | `6b2fae01547b540013dce5a5` | `6b2fb7b3547b540013dce92b` |

Un terzo, alle 14:59 e ancora con il PID nascosto (`6b2fc7f972407700148d7689`), è riuscito in 9 secondi: `6b2fc85072407700148d76af`, da `f7179bf66` a `1fde71575`, PID 61001, confermato da `6b2fc8a404edd3001318fbe7`.
Un quarto, alle 15:58, con il PID visibile (`6b2fd5aca6464f0012032139`): `6b2fd604f33ece0014ff3db3`, 9 secondi, da `1fde71575` a `f47f8ebc5`, PID 74244, confermato da `6b2fd6d272407700148d7c43`.

Dopo ciascuno l'interfaccia ha risposto sulla 8888 senza rifare l'accesso. **Non provati dal vivo**: i rifiuti, un server che non si chiude, un avvio non riuscito, un aggiornamento con pacchetti da installare.
