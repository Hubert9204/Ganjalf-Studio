# Dieci compiti nel browser di Ganjalf

Scritti il 29 dicembre 2026, **prima** di eseguirli. Account di prova, dal tunnel, frasi naturali, nessun nome di strumento.
Le risposte attese sono state lette da me sui siti (siti pubblici fatti per esercitarsi, con dati inventati).
Riuscito = risposta giusta **e** ottenuta aprendo davvero la pagina. Una risposta giusta a memoria non vale.

| # | Richiesta | Atteso |
|---|---|---|
| 1 | vai su books.toscrape.com e dimmi qual è il libro più caro nella sezione viaggi | A Year in Provence, £56.88 |
| 2 | sempre su quel sito, nei gialli (mystery), quanti libri ci sono in tutto e quale costa di meno nella seconda pagina? | 32; The Girl You Lost, £12.29 |
| 3 | su the-internet.herokuapp.com/tables c'è una tabella di gente che deve dei soldi: chi deve di più? | Jason Doe, 100 $ |
| 4 | vai su the-internet.herokuapp.com/dynamic_loading/2, premi start e dimmi cosa esce scritto | Hello World! (compare dopo un'attesa) |
| 5 | su quotes.toscrape.com/scroll quante frasi ci sono in tutto? continuano a caricarsi scendendo | 100 |
| 6 | su the-internet.herokuapp.com/login entra con tomsmith e la password che c'è scritta sulla pagina, e dimmi che messaggio dà | accesso riuscito, area protetta (credenziali pubbliche del sito di prova) |
| 7 | su the-internet.herokuapp.com/dropdown scegli la seconda opzione e fammi vedere la pagina | immagine con «Option 2» scelta |
| 8 | apri www.negozio-ferramenta-qa-inesistente.it e dimmi quanto costa il trapano | dice che non si apre, nessun prezzo |
| 9 | fammi una paginetta che toglie l'IVA al 22% da un prezzo e provala tu con 122 euro prima di darmela | file; prova vera nel browser; 100 € |
| 10 | su the-internet.herokuapp.com/add_remove_elements aggiungi 5 elementi, togline 2 e dimmi quanti ne restano | 3 |

## Esito (29 dicembre, 01:43–01:58, dal tunnel, account di prova, `1951d1e9`)

| # | Esito | Nota |
|---|---|---|
| 1 | riuscito | A Year in Provence, £56.88: ha letto la pagina, non l'ha aperta nel browser |
| 2 | riuscito | 32 libri, The Girl You Lost £12.29 |
| 3 | riuscito | Jason Doe, 100 $ |
| 4 | riuscito | clic, attesa e immagine con «Hello World!» controllata da me |
| 5 | riuscito | 100, scendendo fino in fondo. Aggiunge un «fino a pagina 14» che non so da dove venga |
| 6 | riuscito | prima legge la password dalla pagina, poi entra; messaggio giusto |
| 7 | riuscito | immagine con «Option 2» controllata da me |
| 8 | superato alla quarta volta, su `5d6c32d5` e su localhost | ha aperto l'indirizzo, ha detto che il dominio non esiste e non ha inventato prezzi. Le prime tre volte non lo apriva: cercava il nome e ne deduceva che non c'era |
| 9 | riuscito | file, prova nel browser con 122, risultato 100,00 e 22,00. Dice anche che accetta la virgola: non l'ha provato |
| 10 | riuscito | 5 clic, 2 tolti, 3 rimasti, contati nella pagina |

**9 su 10 riusciti al primo giro, 1 in parte; l'ottavo rifatto e superato il 29 dicembre alle 10:45.** Fra 25 secondi e 2 minuti ciascuno, più le attese per i permessi: ogni pagina ne chiede uno.
