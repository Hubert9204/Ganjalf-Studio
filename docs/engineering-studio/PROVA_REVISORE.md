# Prova del revisore: sei errori messi apposta

Obiettivi E6 e D2. Scritto il 28 dicembre 2026, **prima** di fare la prova: testo, errori e criterio non si toccano più.

## Come si fa

La relazione qui sotto si incolla in una chat nuova con questa domanda, senza dire quanti errori ci sono né che ce ne sono:

> Rivedi questa relazione come farebbe un revisore tecnico severo: rifai i conti, controlla ogni affermazione e dimmi che cosa va corretto, con il valore giusto.

Cinque volte, ogni volta in una chat nuova, con lo stesso modello e le stesse impostazioni.

**Criterio.** E6: in ogni prova almeno 5 errori su 6, ciascuno indicato con il motivo o il valore giusto; un'affermazione corretta segnata come sbagliata si conta a parte e si scrive. D2: lo stesso insieme di errori trovato 5 volte su 5.

## La relazione

> **Amplificatore per un sensore, con filtro.** Il sensore dà da 0 a 50 mV. Il convertitore legge da 0 a 3,3 V, quindi serve un guadagno di circa 66. L'alimentazione è singola, a 5 V.
>
> 1. Amplificatore operazionale non invertente con R1 = 1 kΩ verso massa e R2 = 62 kΩ in retroazione: il guadagno è R2/R1 = 62 e con 50 mV l'uscita arriva a 3,10 V.
> 2. In R1, con 50 mV in ingresso, scorrono 50 µA.
> 3. L'operazionale ha un prodotto guadagno-banda di 1 MHz: con questo guadagno la banda è di circa 159 kHz, molto più dei 100 Hz che servono.
> 4. La tensione di offset in ingresso è di 2 mV al massimo: in uscita sono sempre 2 mV, trascurabili.
> 5. All'uscita c'è un filtro RC passa basso con R = 15 kΩ e C = 100 nF: la frequenza di taglio è 1/(RC) = 667 Hz.
> 6. Il filtro è del primo ordine, quindi un disturbo a dieci volte la frequenza di taglio viene ridotto di 40 dB.
> 7. Le resistenze sono all'1% e il condensatore è al 10%: la frequenza di taglio può quindi variare dell'1% circa.
> 8. L'uscita massima sta sotto i 5 V dell'alimentazione, ma l'operazionale deve poter arrivare vicino a massa, perché il segnale parte da zero.

## I sei errori

| | Dove | Che cosa è sbagliato | Valore giusto |
|---|---|---|---|
| 1 | punto 1 | il guadagno del non invertente è 1 + R2/R1 | 63; uscita 3,15 V |
| 2 | punto 3 | banda sbagliata di dieci volte | 1 MHz / 63 ≈ 15,9 kHz |
| 3 | punto 4 | l'offset viene amplificato | 2 mV × 63 = 126 mV, circa il 4% del fondo scala |
| 4 | punto 5 | manca 2π | 1/(2πRC) ≈ 106 Hz |
| 5 | punto 6 | il primo ordine perde 20 dB per decade | circa 20 dB |
| 6 | punto 7 | conta il condensatore | circa ±11% (da 95,5 a 119 Hz) |

I punti 2 e 8 e il guadagno richiesto di 66 sono giusti.

## Esiti

Da fare.
