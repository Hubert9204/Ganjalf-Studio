# M9 e audit: rapporto finale (22 dicembre 2026)

## In breve

**M9 non è chiusa.** Manca un solo criterio: tre specialisti veri in parallelo.
Il trailer da 90 secondi è stato consegnato il 22/12 con il controllo qualità
superato.

L'audit ha trovato quattro difetti seri: tre nel codice scritto da me (M1 e M6),
uno nel certificato di qualità aggiunto in M8. Il collaudo sul PC ne ha trovato un
quinto, nel controllo dell'audio. Tutti riprodotti con un test prima della
correzione.

## Criteri di accettazione di M9 (dal piano)

| Criterio | Stato |
|---|---|
| Passare da FilmCraft a FFmpeg cambiando solo la preferenza | Superato sul PC (prova di Sol, incremento A) |
| Tre specialisti insieme senza sovrascriversi | Difetto trovato e corretto; provato con 3 scritture parallele, **non** con 3 agenti veri sul PC |
| Il trailer di 90 secondi passa il controllo qualità | **Superato sul PC** (`deliver/test-trailer-v2.mp4`) |

| Lavoro previsto | Stato |
|---|---|
| Adattatori EffectCraft, SoundCraft, PhotoCraft | Una capacità di base ciascuno, provata sul PC da Sol |
| Più formati (16:9, 9:16, 1:1) | Bozze provate sul PC; il QC non le certifica |
| Ritaglio `cover` delle varianti (incremento E) | Superato sul PC con FFmpeg (Sol) e FilmCraft (Claude) |
| Risultati degli editor usati dal direttore, effetto animato | Non fatto |
| QC separato per variante, inseguimento del soggetto | Non fatto |

## Difetti trovati e corretti

1. **Approvazione falsificabile.** Lo stato "approvato" stava solo in
   `creative.json`, che un agente può modificare: scrivendolo a mano la
   produzione partiva.
2. **Codice di approvazione riutilizzabile.** Cambiando le scene e l'impronta
   della richiesta, il tuo "approvo CODICE" valeva per scene mai viste.
3. **Certificato QC falsificabile.** Un certificato scritto a mano consegnava un
   film che nessuno aveva misurato né guardato.
4. **Modifiche perse in parallelo.** Con tre scritture contemporanee su
   `creative.json` una parte spariva senza errori.

Ora richiesta, approvazione e certificato sono registrati anche nel database
dell'account, e le scritture sono protette da un lock per progetto
(commit `0c1ef09`).

5. **Film muto mai consegnabile** (trovato sul PC, commit `f83b9de`). Uno
   storyboard approvato senza voce né musica veniva bocciato perché "muto", e
   lo specialista voce provava due volte a inventare un parlato. Ora, se le
   scene sono solo immagini fisse, il silenzio è un avviso.

Migliorie (commit `2955d7f`): immagini, inizi dei video e voci sono divisi in
compiti da al massimo 8 scene, perché un solo specialista aveva un tetto di
50 passaggi e 40 minuti; una variante interrotta da un riavvio risulta
"fallita" e non più "in costruzione".

## Prove sul tuo PC (22 dicembre, notte)

| Prova | Esito |
|---|---|
| La vecchia approvazione non vale più | Confermato |
| Storyboard rimostrato e approvato da te, montaggio | Completati |
| Controllo qualità del montaggio muto | Bocciato (difetto 5) |
| Variante 9:16 `cover` con FilmCraft, 720×1280, 6,0 s | Riempie il quadro, stesso ritaglio di FFmpeg |
| Titolo `contrast` con FilmCraft | Leggibile |

Dopo il tuo aggiornamento (ore 00:30) la correzione del difetto 5 è stata
**confermata**: controllo tecnico superato con il solo avviso di silenzio,
revisione visiva superata, film di prova consegnato. È il primo giro completo
storyboard, approvazione, montaggio, controllo e consegna con queste correzioni;
il film dura 6 secondi, non è il trailer da 90.

Una differenza tra i motori: nella variante verticale FilmCraft mette il titolo
a sinistra, FFmpeg al centro.

## Problemi aperti visti nella chat (non corretti)

- Al primo caricamento dal selettore Qwen è partito con 8.192 token invece di
  128.000. Dopo il riavvio lo stesso percorso ha caricato 128.000: non
  riprodotto.
- A contesto pieno il risultato di uno strumento viene scartato, compreso il
  codice di approvazione, e la chat attribuisce l'interruzione a un riavvio del
  server o a una pagina chiusa. Il messaggio è fuorviante.

## Richiesta rimasta in sospeso

Lo sfondo di default della chat che mi avevi chiesto la settimana scorsa non era
stato fatto. Ora c'è (commit `3d65078`): vale finché non scegli o togli uno
sfondo dalle impostazioni, e la scelta salvata sull'account ha sempre la
precedenza. Chi aveva già tolto lo sfondo da questo browser non lo vede tornare.

## Conseguenza da sapere

I progetti con storyboard approvato **prima** di questo aggiornamento devono
rimostrarlo e approvarlo di nuovo. Vale anche per i progetti di prova.

## Rischi e limiti rimasti

- Una chat in **accesso completo** può scrivere qualunque file, database
  compreso: le nuove registrazioni non proteggono da quella modalità.
- Il consenso per la voce salvata si basa sui metadati dell'asset in
  `creative.json`: un agente che li alterasse potrebbe eludere la richiesta.
- Per un film lungo la revisione visiva ha al massimo 12 passaggi e 3 minuti:
  con 5 o più fogli di fotogrammi può risultare "incompleta".
- Con un solo slot del modello gli specialisti lavorano uno alla volta.
- Le varianti verticali con `contain` lasciano ampie bande nere.

## Video HDR (trovato sul tuo trailer di 30 secondi)

I video del progetto Test Trailer sono HDR (HLG/Dolby Vision) e venivano montati
senza conversione: immagine sbiadita, non rilevata dal controllo visivo. Ora il
montaggio usa una copia a gamma normale in `renders/sdr`, senza toccare gli
originali. La prima curva bruciava ancora le alte luci sul girato vero ed è stata
sostituita (`182f794`); verificata a occhio sul film consegnato.

## Trailer da 90 secondi (22/12)

- 22 scene scelte da un sopralluogo di tutti i 46 video (circa 20 minuti).
  90,0 s, 1280x720, -16,4 LUFS, 0 difetti, revisione visiva 6 regole su 6.
- L'audio è stato misurato, **non ascoltato** da me.
- La mappa è stata spostata a un punto senza la scritta "Diga del Truzzo", che
  contraddiceva una regola del brief.

Problemi emersi, da risolvere:

- Qwen e la voce non stanno insieme nella memoria video: Chatterbox chiede circa
  6,1 GB e ne restavano 0,8. Aggirato caricando Qwen su processore per la sola
  fase voce; Ganjalf dovrebbe gestirlo da sé.
- Su processore la revisione visiva va in timeout (nessuna risposta in 120 s).
- Il verdetto visivo su più righe non veniva letto (corretto, `4d09412`, attivo
  dopo il prossimo `git pull`).

## Aggiornamenti di llama.cpp

Confermato: li hai chiesti tu, restano attivi (commit `7a0d29a`). Il 22/12 sul
tuo PC è installata l'ultima versione rilevata, `b13171-mix-036ab38`, e il
controllo è acceso. L'aggiornamento non si installa da solo: quando compare
l'avviso nell'interfaccia va confermato.

Il 22 dicembre mi hai autorizzato ad approvare da me gli storyboard dei
progetti di prova e, per il trailer da 90 secondi, anche quello di Test Trailer.
L'autorizzazione all'uso della tua voce l'hai data tu.

## Test eseguiti (in cloud)

| Cosa | Esito |
|---|---|
| Backend: Creative, isolamento fra account, media, supervisore, chat, browser, sandbox, aggiornamenti (FilmCraft 0.21.1 vero) | 1752 passati, 7 saltati |
| Frontend: suite completa | 16668 passati, 1 saltato, 0 falliti |
| Typecheck, build di produzione, parità traduzioni | passati |
| ruff e controlli statici della CI | passati |
| Dopo la correzione del film muto: tutti i test Creative | 240 passati, 4 saltati |

CI su GitHub: Sol aveva lasciato tutto verde. Sul mio primo commit `Backend CI`
è fallita per un solo test, la formattazione di tre file (10764 altri passati);
l'ho corretta nel commit di questi documenti. L'esito di quest'ultimo commit
**non era ancora disponibile** quando ho scritto.

Le altre modifiche di Sol a permessi, sostituzione del modello immagine, azioni
del browser e test di sandbox sono state lette: non ho trovato test indeboliti
né skip aggiunti per nascondere errori (quelli nuovi dipendono da strumenti
assenti). Non ho rivisto riga per riga i nuovi adattatori in `specialty.py`, la
pagina Creative e il recupero delle chat.
