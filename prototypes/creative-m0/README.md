# Creative Studio — M0, prove di fattibilità

Script di prova per la milestone M0 del piano di Creative Studio. **Non fanno parte di Ganjalf**:
non vengono importati dal backend né dal frontend, e non modificano niente di Ganjalf. La prova in
sandbox *usa* il modulo `core.inference.os_sandbox` di Ganjalf così com'è, senza toccarlo.

| File | Cosa fa |
| --- | --- |
| `run_m0_linux.sh` | Esegue tutte le prove su Linux e raccoglie i risultati in `~/GanjalfM0/results` |
| `run_m0_windows.ps1` | Le stesse prove su Windows (scritto senza una macchina Windows: il primo giro è anche il suo collaudo) |
| `m0_headless.py` | FilmCraft headless via MCP: import, taglio, dissolvenza, titolo, fotogramma, OTIO, `.fcproj`, export H.264; impronte dei sorgenti; scritture fuori dal progetto; prove di fuga; VRAM con `nvidia-smi` |
| `m0_desktop.py` | FilmCraft con la finestra, comandato dal canale di controllo (loopback + token) |
| `m0_relay.py` | Prototipo del ponte desktop: il desktop chiama Ganjalf in uscita, messaggi firmati HMAC, metodi ammessi in elenco |
| `docker_probe.sh` | Da un container verso l'app sul desktop: `--network host`, `host-gateway`, ponte |
| `mcp_client.py` | Client MCP stdio minimo, solo libreria standard |
| `make_assets.sh` | Crea i materiali di prova (due clip da 4 s e un logo) |

## Come lanciarle sul tuo PC (Linux)

```sh
git pull
# per la prova nella sandbox di Ganjalf la CLI deve stare dove la sandbox la vede:
sudo install -m 755 ~/.cache/ganjalf-m0/filmcraft-0.21.1-linux-x86_64/bin/filmcraft-cli /usr/local/bin/filmcraft-cli
bash prototypes/creative-m0/run_m0_linux.sh
```

Il primo giro scarica FilmCraft 0.21.1 (121 MB) e ne controlla lo SHA-256. Se la CLI non è ancora in
`/usr/local/bin`, la prova 2 lo dice e salta: si installa con la riga sopra e si rilancia. Lo script
apre e chiude da solo la finestra di FilmCraft. Il token del canale di controllo e il segreto del
ponte vivono solo nell'ambiente dello script e non vengono stampati.

Alla fine allegami in chat i file `.json` e `.txt` di `~/GanjalfM0/results` (niente di segreto: token e segreto non ci finiscono).

Il rapporto con i risultati è in [RAPPORTO.md](RAPPORTO.md).
