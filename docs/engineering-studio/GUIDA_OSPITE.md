# Guida per chi usa Ganjalf da un altro computer

Ganjalf è un assistente che gira sul computer di chi ti ospita. I tuoi documenti e le tue chat restano lì, nel tuo account: gli altri account
non li vedono. Chi amministra quel computer ha però accesso fisico al disco: concorda con lui che cosa caricare.

## Entrare

1. Apri l'indirizzo che ti è stato dato.
2. Scrivi il nome utente e, come password, il **codice di configurazione**: vale una volta sola.
3. Scegli la tua password.

Se l'indirizzo non risponde, chiedi se è cambiato: con l'accesso rapido cambia a ogni riavvio.

## Consultare i documenti

- Un archivio grande si consegna su un disco: chi ti ospita lo assegna al tuo account, e lo trovi già tra le tue knowledge base.
- Pochi file si trascinano nella chat, o si aggiungono a una knowledge base o a un progetto (fino a 200 MB l'uno).
- Tieni una cartella per materia: il nome della cartella compare nelle fonti.
- Nella chat scegli la knowledge base e chiedi con parole tue. Aprendo una fonte arrivi alla pagina citata.

Buone richieste: «Come si ricava la banda di un amplificatore non invertente? Cita la pagina», «Confronta le due dispense sullo slew rate».

## Simulare

Se chi ti ospita ha installato i programmi, chiedi con parole tue: «Simula un filtro RC con taglio a 1 kHz e confrontalo con il conto», «Scrivi un contatore
in VHDL con un testbench che si controlla da solo». Netlist, sorgenti, grafici e dati restano nella cartella della chat, sotto `circuits/` e `hdl/`.
Ganjalf chiede conferma prima di eseguire.

## Che cosa controllare sempre

- **Formule.** Il testo di un PDF le rovina spesso. Ganjalf avvisa quando succede e può aprire la pagina stampata: confronta comunque con l'originale.
- **Numeri e unità.** Chiedi di rifare il conto con Python e di mostrare i passaggi.
- **Fonti.** Se una risposta non cita una pagina, è un'opinione del modello.
- Se i documenti non contengono la risposta, dovrebbe dirtelo. Se invece inventa, segnalalo.

I modelli sono piccoli rispetto a quelli dei servizi a pagamento: sbagliano, a volte con sicurezza. Una simulazione riuscita non è un circuito sicuro.

## Quando sbaglia

Per ora scrivi a chi ti ospita: la domanda, la risposta, che cosa è sbagliato e la pagina giusta. Il pulsante dedicato non c'è ancora.

## Non ancora disponibile

KiCad, PlatformIO, filtri per materia, caricamento riprendibile di archivi, pulsante di segnalazione.
Nel terminale non puoi avviare un sito e aprirlo: i programmi raggiungono internet, ma non se stessi né il computer che ti ospita.
