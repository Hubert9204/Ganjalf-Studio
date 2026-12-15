# Ganjalf Creative Studio - M0 feasibility tests on Windows (x64).
#
#   powershell -ExecutionPolicy Bypass -File prototypes\creative-m0\run_m0_windows.ps1
#
# Needs Python 3 (py or python) and ffmpeg on PATH. Touches nothing of Ganjalf: FilmCraft goes
# to %LOCALAPPDATA%\ganjalf-m0, the work to %USERPROFILE%\GanjalfM0, results to ...\results.
# Never prints the control token or the bridge secret.
# NOTE: written without a Windows machine to try it on; the first run is also its test.
param([switch]$SkipDocker, [string]$GanjalfPython = "")
$ErrorActionPreference = "Continue"

$FcVersion = "0.21.1"
$FcSha256 = "f30e9b77f48a443ad7a226b2a61e7eae12cb72a7cfa242213a768f46f6a14890"
$FcUrl = "https://github.com/storytold/filmcraft/releases/download/v$FcVersion/filmcraft-$FcVersion-windows-x64-portable.zip"

$Kit = $PSScriptRoot
$Repo = (Resolve-Path (Join-Path $Kit "..\..")).Path
$Backend = Join-Path $Repo "studio\backend"
$Cache = Join-Path $env:LOCALAPPDATA "ganjalf-m0"
$Base = Join-Path $env:USERPROFILE "GanjalfM0"
$Results = Join-Path $Base "results"
New-Item -ItemType Directory -Force -Path $Cache, $Results | Out-Null
$Py = if (Get-Command py -ErrorAction SilentlyContinue) { "py" } else { "python" }
if (-not $GanjalfPython) {
    foreach ($c in @("$env:USERPROFILE\.ganjalf-studio\unsloth_studio\Scripts\python.exe",
                     "$env:USERPROFILE\.unsloth\studio\unsloth_studio\Scripts\python.exe")) {
        if (Test-Path $c) { $GanjalfPython = $c; break }
    }
}
function Say($t) { Write-Host "`n== $t" }
function NewSecret { & $Py -c "import secrets; print(secrets.token_hex(32))" }

Say "Sistema"
@("date: $(Get-Date -Format o)", "os: $([Environment]::OSVersion.VersionString)",
  "docker: $(docker --version 2>$null)", "ganjalf python: $GanjalfPython",
  "ganjalf commit: $(git -C $Repo rev-parse --short HEAD 2>$null)") | Tee-Object (Join-Path $Results "system.txt")
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | Tee-Object -Append (Join-Path $Results "system.txt")
}

Say "FilmCraft $FcVersion"
$Zip = Join-Path $Cache "filmcraft-$FcVersion-windows-x64-portable.zip"
if (-not (Test-Path $Zip)) { Invoke-WebRequest -Uri $FcUrl -OutFile $Zip -UseBasicParsing }
if ((Get-FileHash $Zip -Algorithm SHA256).Hash.ToLower() -ne $FcSha256) { Write-Host "checksum FilmCraft errato: mi fermo"; exit 1 }
$FcDir = Join-Path $Cache "filmcraft-$FcVersion"
if (-not (Test-Path $FcDir)) { Expand-Archive -Path $Zip -DestinationPath $FcDir }
$FcCli = (Get-ChildItem $FcDir -Recurse -Filter "filmcraft-cli.exe" | Select-Object -First 1).FullName
$FcApp = (Get-ChildItem $FcDir -Recurse -Filter "filmcraft.exe" | Select-Object -First 1).FullName
& $FcCli --version | Tee-Object -Append (Join-Path $Results "system.txt")

function New-M0Project($name) {
    $p = Join-Path $Base $name
    if (Test-Path $p) { Remove-Item -Recurse -Force $p }
    $src = Join-Path $p "assets\source"
    New-Item -ItemType Directory -Force -Path $src | Out-Null
    ffmpeg -loglevel error -y -f lavfi -i testsrc2=s=1280x720:r=30:d=4 -f lavfi -i sine=f=440:d=4 -c:v libx264 -pix_fmt yuv420p -c:a aac -shortest (Join-Path $src "clip_a.mp4")
    ffmpeg -loglevel error -y -f lavfi -i smptebars=s=1280x720:r=30:d=4 -f lavfi -i sine=f=660:d=4 -c:v libx264 -pix_fmt yuv420p -c:a aac -shortest (Join-Path $src "clip_b.mp4")
    ffmpeg -loglevel error -y -f lavfi -i color=c=orange:s=400x200 -frames:v 1 (Join-Path $src "logo.png")
    return $p
}

Say "1. Headless, senza sandbox"
$P1 = New-M0Project "headless-plain"
& $Py -I (Join-Path $Kit "m0_headless.py") --cli $FcCli --project $P1 --nvenc *> (Join-Path $Results "1_headless_plain.txt")
Write-Host "esito: $LASTEXITCODE"
Copy-Item (Join-Path $P1 "qc\m0_headless.json") (Join-Path $Results "1_headless_plain.json") -ErrorAction SilentlyContinue

Say "2. Headless dentro la sandbox di Ganjalf"
if ($GanjalfPython -and (Test-Path $GanjalfPython)) {
    $P2 = New-M0Project "headless-sandbox"
    & $GanjalfPython -I (Join-Path $Kit "m0_headless.py") --cli $FcCli --project $P2 --ganjalf-backend $Backend --sandbox-mode required --nvenc *> (Join-Path $Results "2_headless_sandbox.txt")
    Write-Host "esito: $LASTEXITCODE"
    Copy-Item (Join-Path $P2 "qc\m0_headless.json") (Join-Path $Results "2_headless_sandbox.json") -ErrorAction SilentlyContinue
} else { Write-Host "Python di Ganjalf non trovato: passa -GanjalfPython C:\...\python.exe" }

Say "3. App desktop con il canale di controllo"
$P3 = New-M0Project "desktop"
$env:FILMCRAFT_CONTROL_TOKEN = NewSecret
$env:M0_BRIDGE_SECRET = NewSecret
$App = Start-Process -FilePath $FcApp -ArgumentList "--control", "9886" -PassThru
Start-Sleep -Seconds 10
& $Py -I (Join-Path $Kit "m0_desktop.py") --clip (Join-Path $P3 "assets\source\clip_a.mp4") --out (Join-Path $Results "3_desktop") *> (Join-Path $Results "3_desktop.txt")
Write-Host "controllo diretto: $LASTEXITCODE"

Say "4. Ponte di prova (stesso PC)"
$Serve = Start-Process -FilePath $Py -ArgumentList "-I", (Join-Path $Kit "m0_relay.py"), "serve", "--port", "8899" -PassThru -WindowStyle Hidden
$Desk = Start-Process -FilePath $Py -ArgumentList "-I", (Join-Path $Kit "m0_relay.py"), "desktop", "--server", "http://127.0.0.1:8899" -PassThru -WindowStyle Hidden
Start-Sleep -Seconds 2
& $Py -I (Join-Path $Kit "m0_relay.py") client --clip (Join-Path $P3 "assets\source\clip_b.mp4") --out (Join-Path $Results "4_relay_local.json") *> (Join-Path $Results "4_relay_local.txt")
Write-Host "ponte locale: $LASTEXITCODE"
Stop-Process -Id $Desk.Id, $Serve.Id -ErrorAction SilentlyContinue

if (-not $SkipDocker -and (docker info 2>$null)) {
    Say "5. Docker Desktop verso l'app sul desktop"
    $Out = Join-Path $Results "5_docker"; New-Item -ItemType Directory -Force -Path $Out | Out-Null
    $Clip = Join-Path $P3 "assets\source\clip_a.mp4"
    docker run --rm -e FILMCRAFT_CONTROL_TOKEN -v "${Kit}:/kit:ro" -v "${Out}:/out" python:3.12-slim `
        python3 -I /kit/m0_desktop.py --host host.docker.internal --port 9886 --clip $Clip --out /out/b_host_internal --desktop-out (Join-Path $Out "b_host_internal") *> (Join-Path $Out "b.txt")
    Write-Host "host.docker.internal: $LASTEXITCODE"
    $Cid = docker run -d --rm -e M0_BRIDGE_SECRET -v "${Kit}:/kit:ro" -v "${Out}:/out" -p 127.0.0.1:8899:8899 python:3.12-slim python3 -I /kit/m0_relay.py serve --bind 0.0.0.0 --port 8899
    Start-Sleep -Seconds 3
    $Desk = Start-Process -FilePath $Py -ArgumentList "-I", (Join-Path $Kit "m0_relay.py"), "desktop", "--server", "http://127.0.0.1:8899" -PassThru -WindowStyle Hidden
    Start-Sleep -Seconds 2
    docker exec -e M0_BRIDGE_SECRET $Cid python3 -I /kit/m0_relay.py client --server http://127.0.0.1:8899 --clip (Join-Path $P3 "assets\source\clip_b.mp4") --out /out/c_relay.json *> (Join-Path $Out "c.txt")
    Write-Host "ponte da container: $LASTEXITCODE"
    Stop-Process -Id $Desk.Id -ErrorAction SilentlyContinue
    docker stop $Cid | Out-Null
}
Stop-Process -Id $App.Id -ErrorAction SilentlyContinue
Remove-Item Env:FILMCRAFT_CONTROL_TOKEN, Env:M0_BRIDGE_SECRET
Say "Fatto. Risultati in $Results"
