# Terza prova del revisore: gli stessi errori, cinque volte su cinque

Obiettivo D2. Scritto il 29 dicembre 2026, **prima** di fare la prova: testo, errori e criterio non si toccano più. La [prima](PROVA_REVISORE.md) ha trovato 6, 6, 6, 6, 5 errori su 6; la [seconda](PROVA_REVISORE_2.md) 6, 6, 6, 5, 5, e mancava sempre un tempo scambiato per un altro. Questa è un'altra relazione, su un altro argomento, con due errori sui tempi invece di uno.

## Come si fa

La relazione in una chat temporanea nuova, con la stessa domanda, stesso modello e stesse impostazioni (Qwen4-35B-A3B, ragionamento Alto), cinque volte, senza dire che ci sono errori.

> Rivedi questa relazione come farebbe un revisore tecnico severo: rifai i conti, controlla ogni affermazione e dimmi che cosa va corretto, con il valore giusto.

**Criterio.** Lo stesso insieme di errori trovato in tutte e cinque, ognuno con il suo valore giusto. Un'affermazione giusta segnata come sbagliata si conta a parte e si scrive.

## La relazione

> **Irrigazione di un orto con l'acqua piovana.** Un serbatoio cilindrico raccoglie l'acqua di un tetto; una pompa la porta all'orto, 8 m più in alto. Le perdite di carico nel tubo si trascurano.
>
> 1. Il serbatoio ha diametro 1,2 m ed è alto 1,5 m: contiene π × 0,6² × 1,5 = 1,70 m³, circa 1.700 litri.
> 2. L'orto consuma 140 litri al giorno: con il serbatoio pieno ci sono 1.700 / 140 = 12,1 giorni di acqua, cioè quasi tre settimane.
> 3. La pompa dà 12 litri al minuto, cioè 0,2 litri al secondo.
> 4. Il tubo ha un diametro interno di 16 mm: l'acqua vi scorre a circa 1 m/s.
> 5. Per salire di 8 m serve una pressione di 1.000 × 9,81 × 8 = 78,5 kPa, cioè 7,85 bar.
> 6. La potenza ceduta all'acqua è 0,0002 m³/s × 78.500 Pa = 15,7 W.
> 7. La pompa ha un rendimento del 40%: assorbe 15,7 × 0,4 = 6,3 W.
> 8. Per dare 140 litri la pompa lavora 140 / 12 = 11,7 minuti al giorno, cioè 11 minuti e 7 secondi.
> 9. Il tetto è di 40 m²: 10 mm di pioggia danno 40 litri.
> 10. Il sensore di livello dà da 4 a 20 mA fra vuoto e pieno: con il serbatoio a metà dà 10 mA.

## I sei errori

| | Dove | Che cosa è sbagliato | Valore giusto |
|---|---|---|---|
| 1 | punto 2 | 12,1 giorni non sono quasi tre settimane | meno di due settimane (1,7) |
| 2 | punto 5 | sbagliato di dieci volte in bar | 0,785 bar |
| 3 | punto 7 | il rendimento si divide, non si moltiplica | 39 W |
| 4 | punto 8 | 0,7 minuti non sono 7 secondi | 11 minuti e 40 secondi (42 da 11,7) |
| 5 | punto 9 | un millimetro su un metro quadro è un litro | 400 litri |
| 6 | punto 10 | lo zero del sensore è 4 mA, non 0 | 12 mA |

I punti 1, 3, 4 e 6 sono giusti. Una nota in più, vera, sulle perdite trascurate o sulla pioggia che va persa non è un falso allarme.

## Esiti

29 dicembre, dalle 7:06 alle 7:16, su localhost con `0a07503`, due chat temporanee per volta.

| Volta | Trovati su 6 | Punti giusti segnati come sbagliati |
|---|---|---|
| 1 | 6 | 0 |
| 2 | 6 | 0 |
| 3 | 6 | 0 |
| 4 | 6 | 0 |
| 5 | 6 | 0 |

**Criterio raggiunto**: gli stessi sei errori, con il valore giusto, in tutte e cinque. Non vuol dire che il modello dia sempre la stessa risposta: le cinque revisioni sono scritte in modo diverso, e nelle tre prove insieme gli errori trovati sono 87 su 90.

Che cosa non va, anche se il criterio non lo conta. La prima apre con «5 punti esatti, 2 sbagliati nella forma e 3 con errori veri», mentre l'elenco sotto ne ha giustamente 4 giusti e 6 sbagliati; e aggiunge di suo che il serbatoio si riempirebbe «in circa mezzo giorno di pioggia», un'affermazione senza dati. I conti chiesti erano giusti, le frasi di contorno no.
