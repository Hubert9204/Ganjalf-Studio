# Engineering Studio multidisciplinare

Chi ha un problema tecnico lo racconta con le sue parole. Ganjalf capisce di che disciplina si tratta, chiede solo i dati che mancano, calcola,
controlla e spiega. Nessun documento, nessun nome di programma, nessuna competenza richiesta.

## Come funziona

Uno strumento solo, `engineering`, è sempre a disposizione del modello nelle chat che possono usare strumenti. Non dipende da parole chiave: chi
chiede «si scalderà troppo?» non scrive «resistenza termica». Il modello lo usa in tre passi:

1. **senza niente**: elenca le discipline, che cosa si può calcolare su questo computer e che cosa **non è coperto**;
2. **con una capacità**: riceve la scheda, cioè i dati che servono, l'unità, come trovarli senza strumenti, i valori presi se mancano, i limiti;
3. **con i dati**: legge le unità, dice quali dati mancano invece di inventarli, calcola, controlla, salva i file.

```
core/engineering/
  capability.py   il contratto: Input, Capability, Job; unità, forbici («250..350 W»), dati mancanti, errori tutti insieme
  catalogue.py    il registro delle capacità e lo strumento `engineering`
  thermal.py      termica: la rete di temperature, enclosure_temperature, heat_network
  storage.py      termica: keeps_hot_or_cold
  pipe.py         fluidi: pipe_flow
  beam.py         meccanica: beam_bending
  calculate.py, circuit.py, digital.py, spread.py   quelli di prima, invariati, raggiungibili anche dal registro
  programs.py     programmi esterni in sandbox senza rete, file scritti in modo sicuro (invariato)
```

Riusa ciò che c'è: la cartella della chat, la sandbox, i permessi, il pulsante di arresto, il blocco degli ospiti a disco pieno, gli agenti.
**I permessi guardano dentro la chiamata**: leggere una scheda non chiede niente; un testbench Verilog che lancia un programma chiede conferma anche se
arriva attraverso `engineering`.

### Che cosa dichiara una capacità

Nome, disciplina, una riga con le parole di chi ha il problema, tipo (calcolo o simulazione, mai misura), dati (unità, minimo e massimo, valore
predefinito, come si trova), metodo, controlli, limiti di validità, programmi necessari e programmi che aiutano se ci sono.

### Aggiungere una capacità

Una `Capability` con la sua funzione `work(job) -> dict`, e una riga in `catalogue.py`. Condizioni per entrare:

- due strade indipendenti per lo stesso numero, e `ok: false` se non coincidono;
- risultati noti (formule o casi pubblicati) nei test, scritti senza usare il codice provato;
- limiti di validità dichiarati, e come si comporta con dati mancanti, sbagliati, impossibili;
- file che bastano a rifare il calcolo altrove;
- dove qualcuno può farsi male, **nessuna misura con cui costruire**: lo decide il codice, non il modello;
- la descrizione di `engineering` è letta a ogni chat: resta corta (un test lo controlla). Oltre una dozzina di capacità elencherà solo le discipline.

## Che cosa c'è adesso

| Disciplina | Capacità | Controllo indipendente |
|---|---|---|
| Termica | `enclosure_temperature`: qualcosa di caldo chiuso in un mobile, una scatola, un armadio; aperture o ventola che bastano | bilancio del calore; ricerche monodimensionali al posto della matrice; ngspice sulla stessa rete, dove c'è |
| Termica | `heat_network`: parti collegate da resistenze, pareti, superfici, aria; a regime e nel tempo | bilancio del calore; ngspice |
| Termica | `keeps_hot_or_cold`: quanto resta caldo un boiler spento, una pentola chiusa, un serbatoio; quanto ci mette a scaldarsi | la stessa curva con un'altra equazione e altri passi |
| Fluidi | `pipe_flow`: quanta acqua o aria passa in un tubo, in quanto si riempie qualcosa, che pompa o diametro basta | Colebrook contro Churchill |
| Meccanica | `beam_bending`: mensole, barre, travi: quanto si flettono, se si rompono, che cosa basta | formule contro elementi finiti |
| Elettronica | `simulate_circuit`, `simulate_digital` | come prima |
| Generale | `calculate` | come prima |

**Non coperte**, e lo strumento lo dice: parti e assiemi interi, aria e acqua attorno alle forme, controllo e robotica, civile e strutture, materiali e processi chimici.

## Programmi esterni valutati (26/12/2026, niente è stato installato)

| Programma | Serve a | Licenza | Installazione su Fedora/Nobara | Giudizio |
|---|---|---|---|---|
| [CalculiX](https://packages.debian.org/bookworm/calculix-ccx) (`ccx`) | elementi finiti: strutture, calore | GPL-2 | su Debian 5,4 MB installati; per Fedora la [richiesta di pacchetto](https://bugzilla.redhat.com/show_bug.cgi?id=566972) risulta chiusa senza esito: va compilato o preso con FreeCAD | **primo candidato**: piccolo, da riga di comando, un file entra e un file esce, come ngspice |
| [Gmsh](https://packages.fedoraproject.org/pkgs/gmsh/gmsh-common/index.html) | la griglia per gli elementi finiti | GPL-2+ con eccezione fino alla 4.15; la 5.0.0 su PyPI è AGPL-3+ | pacchetto Fedora 4.15; su PyPI 38 MB | insieme a CalculiX |
| [FreeCAD](https://www.freecad.org/downloads.php) | CAD con finestra, guida CalculiX e Gmsh | LGPL-2.1+ | versione 1.1.1 | non necessario per calcolare: i modelli 3D li fa già `creative_cad` (build123d). Utile come applicazione per chi vuole ritoccare a mano |
| [OpenModelica](https://openmodelica.org/download/download-linux) | sistemi nel tempo: controllo, energia, idraulica | OSMC-PL, utilizzabile come AGPL-3 | archivio RPM del progetto; compilatore senza grafica disponibile a parte | secondo candidato, per controllo ed energia; compila un programma a ogni modello, quindi serve un compilatore nella sandbox |
| [OpenFOAM](https://openfoam.org/14) | fluidodinamica | GPL-3 | circa 0,7 GB il solo pacchetto Ubuntu della versione 14; archivio COPR per Fedora fermo alla 40 | **rimandato**: griglie e tempi lunghi, risultati facili da sbagliare senza esperienza; un errore è difficile da riconoscere da soli |
| [python-control](https://pypi.org/project/control/) | regolatori, stabilità | BSD-3 | 0,6 MB; vuole anche scipy | **il passo più economico** per il controllo |
| [CoolProp](https://pypi.org/project/CoolProp/) | proprietà di acqua, aria, refrigeranti | MIT | 11 MB | utile per fluidi ed energia |
| [Cantera](https://pypi.org/project/Cantera/) | equilibri chimici, combustione | BSD-3 | 12 MB | solo quando servirà la chimica; dati e limiti da curare |

Tutti girerebbero come processi separati nella sandbox senza rete. Le dimensioni PyPI sono quelle dei file da scaricare per Linux.
La licenza di FreeCAD e le voci sulla difficoltà d'uso sono valutazioni mie, da confermare prima di integrare.

## Percorso

Ogni passo entra solo con le condizioni scritte sopra. Il tempo non è indicato: dipende dalle prove, non dal codice.

| Priorità | Passo | Perché | Si ritiene fatto quando |
|---|---|---|---|
| 1 | Collaudo dal vivo più largo, con altri modelli e altre persone | finora poche richieste, un solo modello ([COLLAUDO_PC.md](COLLAUDO_PC.md)) | 20 richieste confuse su 20 trovano la capacità giusta o nessuna; 0 numeri inventati; risposte rilette da un tecnico |
| 2 | Confronto con misure vere | oggi i controlli sono fra calcoli: dicono che i conti sono giusti, non che il mondo sia così | un termometro in un mobile, un calibro sotto una mensola, un secchio e un cronometro: misura dentro la forbice in 5 casi su 5 |
| 3 | Casa ed energia: dispersioni, tempi e costi, batteria e pannello | usa `heat_network`; interessa a chiunque | bilanci annuali contro un caso pubblicato; nessuna promessa di risparmio |
| 4 | Regolatori (`control_loop`, python-control) | robotica e termostati; dipendenza minima | risposta e margini contro ngspice sullo stesso anello |
| 5 | Telaio di più aste | estende la trave; ancora senza programmi | contro casi pubblicati e CalculiX, dove c'è |
| 6 | Pezzo 3D sotto carico: `creative_cad` + Gmsh + CalculiX | unisce modello e verifica | mensola a L entro il 5 % da un caso di riferimento, con la griglia raffinata due volte |
| 7 | OpenModelica | sistemi grandi | solo se 3 e 4 non bastano |
| 8 | Civile, chimica, OpenFOAM | rischio alto, controllo difficile | serve prima uno specialista che ne fissi i limiti |

L'elettronica prosegue nel suo piano ([PIANO.md](PIANO.md)): KiCad e firmware vengono prima dei passi 5-8.
