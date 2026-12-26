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

Sul computer del proprietario: vedi [COLLAUDO_PC.md](COLLAUDO_PC.md). Finché lì non c'è un ciclo riuscito dopo la protezione, il funzionamento dal vivo **non è dimostrato**.
