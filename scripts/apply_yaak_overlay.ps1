# Copies IGAR Reliability Center files into vendor/yaak/apps/yaak-client
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$YaakClient = Join-Path $Root "vendor\yaak\apps\yaak-client"
$Overlay = Join-Path $Root "igar-ui-overlay\apps\yaak-client"

if (-not (Test-Path $YaakClient)) {
    throw "Yaak client not found at $YaakClient. Clone https://github.com/mountain-loop/yaak.git into vendor\yaak first."
}

Copy-Item -Path "$Overlay\*" -Destination $YaakClient -Recurse -Force
Write-Host "Applied IGAR UI overlay to $YaakClient"
