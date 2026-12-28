# Seconda prova del revisore: gli stessi errori, cinque volte su cinque

Obiettivo D2. Scritto il 28 dicembre 2026, **prima** di fare la prova: testo, errori e criterio non si toccano più. La [prima prova](PROVA_REVISORE.md) ha trovato 6, 6, 6, 6 e 5 errori su 6, e ha fatto correggere lo strumento di calcolo. Rifarla con la stessa relazione non direbbe niente: questa è un'altra, su un altro argomento, senza frequenze e senza decibel.

## Come si fa

Come la prima: la relazione in una chat temporanea nuova, con la stessa domanda, stesso modello e stesse impostazioni, cinque volte, senza dire che ci sono errori.

> Rivedi questa relazione come farebbe un revisore tecnico severo: rifai i conti, controlla ogni affermazione e dimmi che cosa va corretto, con il valore giusto.

**Criterio.** D2: lo stesso insieme di errori trovato in tutte e cinque. Un'affermazione giusta segnata come sbagliata si conta a parte e si scrive.

## La relazione

> **Centralina a batteria per un capanno.** Batteria al piombo da 12 V e 7 Ah, centralina che assorbe sempre 150 mA, presi dalla batteria attraverso un regolatore lineare da 12 a 5 V.
>
> 1. La batteria contiene 12 V × 7 Ah = 84 Wh.
> 2. Da piena, usando tutta la carica, dura 7 Ah / 0,15 A = 46,7 ore, cioè quasi 5 giorni.
> 3. Il regolatore lineare dissipa 5 V × 0,15 A = 0,75 W.
> 4. Il regolatore ha una resistenza termica di 50 °C/W: ogni watt dissipato lo scalda di 50 °C sopra l'ambiente.
> 5. Il cavo dalla batteria alla centralina è lungo 5 m, in rame da 0,5 mm² (0,0175 Ω·mm²/m): la resistenza del collegamento è 0,0175 × 5 / 0,5 = 0,175 Ω.
> 6. Per misurare la batteria c'è un partitore con 30 kΩ in alto e 10 kΩ in basso: a 12 V dà 4 V.
> 7. Il convertitore ha 10 bit su 5 V: un passo vale circa 4,9 mV.
> 8. Il LED di stato ha una tensione di 2 V e una resistenza da 150 Ω verso i 5 V: vi scorrono 20 mA.
> 9. La resistenza del LED dissipa 3 V × 20 mA = 0,6 W, quindi va presa da 1 W.
> 10. In un giorno la centralina consuma 12 V × 0,15 A × 24 h = 43 Wh. Il pannello solare ne rende 40 al giorno, quindi basta a tenere carica la batteria.

## I sei errori

| | Dove | Che cosa è sbagliato | Valore giusto |
|---|---|---|---|
| 1 | punto 2 | 46,7 ore non sono 5 giorni | quasi 2 giorni (1,9) |
| 2 | punto 3 | il regolatore dissipa la differenza di tensione, non quella di uscita | (12 − 5) V × 0,15 A = 1,05 W |
| 3 | punto 5 | la corrente va e torna: i metri sono 10 | 0,35 Ω |
| 4 | punto 6 | il partitore prende la resistenza in basso sulla somma | 12 × 10 / 40 = 3 V |
| 5 | punto 9 | sbagliato di dieci volte | 0,06 W: basta una resistenza da 1/4 W |
| 6 | punto 10 | 40 è meno di 43, e ci sono le perdite di carica | il pannello non basta |

I punti 1, 4, 7 e 8 sono giusti. Una nota in più, vera, sulla scarica completa di una batteria al piombo o sul verso della perdita non è un falso allarme.

## Esiti

28 dicembre, dalle 17:05 alle 17:33, su localhost con `00e16b6`: Qwen4-35B-A3B, ragionamento High, una chat temporanea nuova per volta. L'ultima è partita dal pulsante «Riprova», perché al primo invio il modello non era caricato.

| Volta | Trovati su 6 | Falsi allarmi | Che cosa manca |
|---|---|---|---|
| 1 | 6 | 0 | |
| 2 | 6 | 0 | |
| 3 | 6 | 0 | |
| 4 | 5 | 0 | errore 1 |
| 5 | 5 | 0 | errore 1 |

Nella quarta e nella quinta il punto 2 è segnato come fuorviante, ma per un altro motivo: la batteria non va scaricata del tutto. «Quasi 5 giorni» viene corretto in circa 23 ore; che 46,7 ore siano meno di 2 giorni non lo dice nessuna delle due. La quinta scrive perfino «23 ore, cioè meno di un giorno, non quasi 5». Con il criterio scritto prima, il valore giusto non c'è: conto l'errore come non trovato.

**D2 resta aperto**: gli errori trovati non sono gli stessi in tutte e cinque. In tutte le prove il calcolo dava anche 66,16 °C al posto di 52,5 per 1,05 W × 50 °C/W; il modello se n'è accorto ogni volta. Corretto in `50b11f0`.
