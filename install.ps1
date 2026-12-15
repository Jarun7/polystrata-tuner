# One-click setup: installs Hermes Agent if missing, points it at the local model,
# and adds the Local AI app to the desktop and to Windows startup.
param([switch]$NoStartup)
$ErrorActionPreference = 'Stop'
$here  = Split-Path -Parent $MyInvocation.MyCommand.Path
$poly  = 'E:\AI\PolyStrata'
$app   = Join-Path $here 'local-ai.exe'

if (-not (Test-Path (Join-Path $poly 'terminal\.venv\Scripts\python.exe'))) { throw "PolyStrata is not installed in $poly" }
if (-not (Test-Path $app)) { throw 'local-ai.exe is missing next to this script' }
$cfg = Get-ChildItem (Join-Path $poly 'terminal') -Filter 'strata-*swift*.json' | Select-Object -First 1
if (-not $cfg) { throw 'The Swift model is not set up in PolyStrata' }
$modelName = (Get-Content $cfg.FullName -Raw | ConvertFrom-Json).model_name

function Find-Hermes {
    foreach ($n in 'hermes.exe', 'hermes.cmd') {
        $p = Join-Path $env:LOCALAPPDATA "hermes\bin\$n"
        if (Test-Path $p) { return $p }
    }
    $c = Get-Command hermes -ErrorAction SilentlyContinue
    if ($c) { return $c.Source }
}

$hermes = Find-Hermes
if (-not $hermes) {
    Write-Host 'Installing Hermes Agent from hermesagent.com (Nous Research). This downloads Python, Node.js and other tools ...'
    $script = Join-Path $env:TEMP 'hermes-install.ps1'
    Invoke-WebRequest -UseBasicParsing 'https://hermesagent.com/install.ps1' -OutFile $script
    powershell -NoProfile -ExecutionPolicy Bypass -File $script -NonInteractive -SkipComputerUse
    $hermes = Find-Hermes
    if (-not $hermes) { throw 'Hermes Agent did not install; see the messages above' }
}

Write-Host 'Pointing Hermes at the local model ...'
$hermesCfg = Join-Path $env:LOCALAPPDATA 'hermes\config.yaml'
if (Test-Path $hermesCfg) { Copy-Item $hermesCfg "$hermesCfg.before-local-ai" -Force }
$settings = [ordered]@{
    'model.provider'       = 'custom'
    'model.base_url'       = 'http://127.0.0.1:8080/v1'
    'model.default'        = $modelName
    'model.api_key'        = 'local'
    'model.context_length' = '131072'
    # summarise older messages when the context fills up, using the local model (/compress does it by hand)
    'compression.enabled'  = 'true'
}
foreach ($k in $settings.Keys) {
    & $hermes config set $k $settings[$k]
    if ($LASTEXITCODE -ne 0) { throw "Hermes did not accept the setting $k" }
}

$shell = New-Object -ComObject WScript.Shell
function Add-Shortcut($folder) {
    $s = $shell.CreateShortcut((Join-Path $folder 'Local AI.lnk'))
    $s.TargetPath = $app
    $s.WorkingDirectory = $here
    $s.Save()
}
Add-Shortcut ([Environment]::GetFolderPath('Desktop'))
Add-Shortcut ([Environment]::GetFolderPath('Programs'))
if (-not $NoStartup) { Add-Shortcut ([Environment]::GetFolderPath('Startup')) }

Write-Host 'Done. Opening Local AI ...'
Start-Process $app -WorkingDirectory $here
