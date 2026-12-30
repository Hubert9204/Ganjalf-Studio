# Engineering Studio: manuale d’uso

Con Engineering Studio scrivi in chat quello che ti serve, con parole tue. Ganjalf cerca nelle dispense, fa i conti con le unità di misura e simula i circuiti. **Non ci sono programmi da aprire né comandi da imparare**: gli strumenti si attivano da soli quando la richiesta li riguarda.

Engineering Studio è ancora in prova. Alcuni pulsanti sono in inglese: qui trovi i nomi esatti da cercare.

| Voglio… | Scrivo in chat, per esempio |
| --- | --- |
| capire un argomento dalle dispense | «Spiegami lo slew rate con le dispense. Cita la pagina» |
| fare un conto | «Quanta potenza dissipa una resistenza da 220 Ω a 12 V?» |
| simulare un circuito | «Simula un filtro RC con taglio a 1 kHz e confrontalo con il conto a mano» |
| scrivere Verilog o VHDL | «Scrivi un contatore modulo 6 in VHDL con un testbench e simulalo» |

## Come faccio a entrare

1. Apri l’indirizzo che ti ha dato chi ospita Ganjalf.
2. Scrivi il tuo nome utente.
3. Come password incolla il **codice di configurazione**. Vale una volta sola e scade dopo 60 minuti.
4. Nella pagina successiva incolla di nuovo il codice in «Password attuale», poi scegli la tua password: almeno 8 caratteri.
5. Se compare la finestra di benvenuto, scegli «Salta configurazione».

Dalla volta dopo bastano nome utente e password.

## Come faccio a iniziare una chat

1. Scegli **Nuova chat**, in alto a sinistra.
2. Se accanto al microfono leggi «Scegli un modello», aprilo e scegli il modello che ti ha indicato chi ospita Ganjalf.
3. Controlla che **Strumenti** sia acceso, cioè azzurro: senza, Ganjalf non può simulare.
4. Scrivi la richiesta e premi Invio.

Usa una chat nuova per ogni argomento: le risposte restano più precise.

## Come faccio a usare le dispense già caricate

In una chat senza file tuoi Ganjalf cerca da solo negli archivi assegnati al tuo account: fai la domanda e basta.

Per cercare in un archivio solo:

1. Sotto la casella del messaggio premi **+**, poi **Chat con i file**.
2. Accanto agli altri pulsanti compare **File**: aprilo.
3. Sotto «Cerca in» scegli il nome dell’archivio, per esempio «Dispense».

## Come faccio a caricare i miei file

1. Premi **+**, poi **Chat con i file**.
2. Premi **Aggiungi file** e scegli i documenti, oppure trascinali nella chat.
3. Aspetta che finisca l’indicizzazione, poi scrivi la domanda.

Ogni file può arrivare a 200 MB. Da fuori casa, con l’indirizzo Cloudflare, il limite è 100 MB. Un archivio intero va consegnato su un disco a chi ospita Ganjalf.

## Come faccio a fare una buona domanda sulle dispense

| Se vuoi… | Scrivi |
| --- | --- |
| la fonte | «…e cita la pagina» |
| restare su un corso | «Cerca solo nelle dispense di Elettronica» |
| una formula esatta | «Apri la pagina stampata e trascrivi la formula» |
| solo ciò che c’è scritto | «Senza aggiungere nulla di tuo» |
| confrontare due testi | «Confronta le due dispense sullo slew rate» |

Per restare su un corso conta il nome della cartella o del file: tieni una cartella per materia.

## Come faccio a controllare la risposta

- Apri la fonte indicata nella risposta e leggi la pagina.
- Controlla sempre le formule sull’originale, perché il testo dei PDF spesso le rovina.
- Se sotto la risposta c’è un avviso su una pagina, vuol dire che Ganjalf l’ha nominata senza averla letta.
- Se manca la pagina, considera la frase un’opinione del modello.

## Come faccio a fare un conto

Scrivi i dati **con le unità**: «12 V», «4,7 kΩ», «100 nF». Ganjalf segnala come errore un conto senza senso, per esempio volt sommati ad ampere.

- «Dimensiona la resistenza per un LED da 2 V e 15 mA alimentato a 5 V, valore E24.»
- «Quanto può variare la frequenza di taglio se R è all’1% e C al 10%?»

## Come faccio a chiedere se una cosa si scalda, si piega o basta

Racconta il problema come lo diresti a un amico, senza nominare strumenti: «vorrei mettere il PC in un mobile, si scalderà troppo?»,
«ho una mensola che si imbarca con i libri».

1. Ganjalf ti chiede solo le misure che può sapere soltanto tu e ti dice come trovarle. Se un valore non lo sai, dai una forbice: «tra 250 e 350 W».
2. Fa il conto in due modi diversi e, se non coincidono, non ti dà il risultato.
3. Ti dice la risposta, la forbice, che cosa ha supposto e che cosa resta fuori. Nella cartella della chat trovi grafico, dati e modello
   (`thermal/`, `mechanics/` o `fluids/`).

È una stima, non una misura. Se qualcuno può farsi male (un soppalco, un ponticello, un'altalena) Ganjalf non dà la misura con cui costruire: serve
un tecnico. Oggi copre calore, acqua e aria nei tubi, travi e mensole, circuiti e conti con le unità; per il resto dice che non è coperto.

## Come faccio a simulare un circuito

1. Descrivi il circuito, i valori e che cosa vuoi sapere.
2. Ganjalf prepara la simulazione. Se chiede il permesso, leggi che cosa vuole eseguire e premi **Allow**.
3. Se la simulazione dà errore, aspetta: di solito corregge e riprova da solo.
4. Leggi la tabella finale, con il conto a mano, il valore simulato e lo scostamento.

Esempio completo, provato con Qwen:

> Dimensiona un amplificatore non invertente con guadagno 10 usando la R1 indicata nella dispensa, scegli R2 in serie E24 e simulalo con un operazionale con prodotto guadagno-banda di 1 MHz. Dimmi guadagno in continua, banda a -3 dB e quanto si discosta dal conto a mano.

| Grandezza | Conto a mano | Simulazione |
| --- | --- | --- |
| Guadagno in continua | 10,149 | 10,149 |
| Banda a -3 dB | 98,53 kHz | 98,54 kHz |

| Se vuoi vedere… | Chiedi |
| --- | --- |
| la risposta in frequenza | «Mostrami il grafico da 10 Hz a 1 MHz» |
| l’andamento nel tempo | «Simula 5 ms con un’onda quadra da 1 V» |
| i punti di lavoro | «Dammi tensioni e correnti a riposo» |
| l’effetto di un componente | «Ripeti con C da 10 nF e 100 nF e confronta» |

## Come faccio a usare un modello del costruttore

1. In una chat già iniziata apri il titolo in alto e scegli **Carica nella cartella della chat**.
2. Seleziona il file `.lib` o `.mod` del componente.
3. Scrivi «Usa il modello nel file diodo.lib», con il nome del tuo file.

Un modello che contiene comandi, e non solo componenti, viene rifiutato per sicurezza.

## Come faccio a scrivere e provare Verilog o VHDL

1. Descrivi il circuito e di’ in quale linguaggio lo vuoi.
2. Chiedi sempre un **testbench che si controlla da solo**: senza controlli la simulazione non dimostra nulla, e Ganjalf non la conta come riuscita.
3. Se chiede il permesso di eseguire, premi **Allow**.
4. Alla fine leggi quali casi ha provato e quali no.

> Scrivi un contatore modulo 6 in VHDL con abilitazione e reset sincrono, con un testbench che ne verifichi davvero il comportamento, e simulalo.

Uno o due errori prima del risultato sono normali: Ganjalf li legge e corregge il codice.

| Se vuoi… | Chiedi |
| --- | --- |
| vedere i segnali | «Mostrami le forme d’onda» |
| aprire i segnali sul tuo computer | scarica il file `waves.vcd` e aprilo con GTKWave |
| provare il tuo codice | incollalo nel messaggio e scrivi «Simula questo e trova l’errore» |

Non carica nulla su FPGA o schede vere.

## Come faccio a scaricare i file

Ogni chat ha la sua cartella. In alto a destra, quando ci sono file, compare l’icona di una cartella: aprila e scegli il file da scaricare.

| File | Che cosa contiene |
| --- | --- |
| `circuits/…/circuit.cir` | il circuito, da aprire con ngspice |
| `hdl/…/*.vhd`, `*.v` | i sorgenti Verilog o VHDL |
| `hdl/…/waves.vcd` | le forme d’onda, per GTKWave |
| file `.png` | i grafici |

## Come faccio a segnalare una risposta sbagliata

1. Sotto la risposta premi i tre puntini.
2. Scegli **Segnala un errore**.
3. Scrivi che cosa non va e, se la conosci, la risposta giusta con la pagina.
4. Premi **Invia**.

Chi ospita Ganjalf riceve la domanda, quella risposta e quello che hai scritto. Il resto della chat no.

## Se qualcosa non va

| Che cosa vedi | Che cosa fare |
| --- | --- |
| L’indirizzo non si apre | Chiedi quello nuovo: con Cloudflare cambia a ogni avvio |
| Il codice di configurazione non va | È scaduto o già usato: fattene dare un altro |
| Risponde senza guardare le dispense | Scrivi «cerca nelle dispense», oppure scegli l’archivio: **+**, **Chat con i file**, **File** |
| Non simula | Controlla che **Strumenti** sia azzurro, poi scrivi «simulalo con ngspice» o «con GHDL» |
| Dice che manca un programma | Mandalo a chi ospita Ganjalf: va installato sul suo computer |
| «Waiting for approval» | Aspetta te: leggi e premi **Allow** oppure **Deny** |
| «Risposta interrotta» | Premi **Riprova** o **Riprendi** |
| «Low on disk space» | Il disco è quasi pieno: avvisa chi ospita Ganjalf |
| La risposta tarda a partire | Il modello è uno solo e chi ospita Ganjalf ha la precedenza |

## Che cosa non può ancora fare

- Disegnare un circuito stampato. Uno schema dei collegamenti sì, anche come file KiCad; e un file KiCad tuo lo controlla, se chi ospita Ganjalf ha installato KiCad 8 o più recente.
- Caricare un programma su una scheda. Per Arduino lo scrive, lo compila e lo prova su una scheda simulata; per ESP32 e altre no.
- Riprendere da solo un caricamento interrotto.
- Aprire nel terminale un sito che hai avviato tu.

## Prima di costruire davvero

**Una simulazione riuscita non dimostra che il circuito vero funzioni o sia sicuro.** Con tensione di rete, correnti alte, batterie al litio o uso medico fai controllare il progetto a una persona qualificata.

Anche il modello può sbagliare con sicurezza. In un lavoro da consegnare ricontrolla formule, numeri e fonti.

## Chi vede le mie cose

Gli altri account non vedono le tue chat né i tuoi documenti. Tutto resta sul computer di chi ospita Ganjalf, che ha accesso al disco: concorda con lui che cosa caricare.

## Per chi ospita Ganjalf

Serve `main` dal 28 dicembre 2026 in poi. Se nel menu di un account non trovi «Cartelle da consultare», sta girando una versione precedente: aggiornala.

### Installare e avviare

```
sudo dnf install ngspice iverilog ghdl gtkwave tesseract tesseract-langpack-ita
cd ~/Ganjalf-Studio && git checkout main && git pull --ff-only && bash scripts/ganjalf-launch.sh
```

### Creare l’accesso

1. Impostazioni, **Account**, **Crea account**: scegli il nome.
2. Copia il codice e consegnalo in privato: scade dopo 60 minuti.
3. In **Remoto e LAN** avvia «Remote access» e manda l’indirizzo. Cambia a ogni avvio.

### Assegnare un archivio

1. Copia l’archivio in una cartella del computer, fuori da quelle di Ganjalf.
2. Spegni l’accesso remoto: finché è acceso le cartelle non si possono scegliere.
3. Impostazioni, **Account**, i tre puntini accanto al nome, **Cartelle da consultare**, **Aggiungi cartella**.
4. Aspetta che il numero dei documenti smetta di crescere, poi riaccendi l’accesso remoto.

Ganjalf legge i file e non li modifica.

### Tenere il controllo

| Voglio… | Dove |
| --- | --- |
| fermare quello che sta eseguendo | Account, i tre puntini, **Ferma i suoi lavori** |
| togliere l’accesso | Account, i tre puntini, **Disattiva** |
| dare un nuovo codice | Account, i tre puntini, **Rigenera codice di configurazione** |
| leggere gli errori segnalati | Account, in fondo, **Risposte segnalate** |
