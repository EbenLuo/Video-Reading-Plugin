<#
.SYNOPSIS
    Installs Video-Reading-Plugin globally into Antigravity (~/.gemini/config/plugins/video-reading-plugin).
#>
param(
    [switch]$SkipPip,
    [string]$TargetDir = (Join-Path $env:USERPROFILE ".gemini\config\plugins\video-reading-plugin")
)

$ErrorActionPreference = "Stop"
$SourceRoot = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host "==> Video-Reading-Plugin Global Installer" -ForegroundColor Cyan
Write-Host "    Source : $SourceRoot"
Write-Host "    Target : $TargetDir"

if (-not $SkipPip) {
    Write-Host "==> Installing Python dependencies..." -ForegroundColor Yellow
    python -m pip install -r (Join-Path $SourceRoot "requirements.txt")
}

if (Test-Path $TargetDir) {
    Write-Host "==> Updating existing plugin installation..." -ForegroundColor Yellow
} else {
    New-Item -ItemType Directory -Force -Path $TargetDir | Out-Null
}

$ItemsToCopy = @(
    "plugin.json",
    "mcp_config.json",
    "README.md",
    "LICENSE",
    "requirements.txt",
    "assets",
    "server",
    "rules",
    "skills"
)

foreach ($item in $ItemsToCopy) {
    $src = Join-Path $SourceRoot $item
    $dst = Join-Path $TargetDir $item
    if (Test-Path $src) {
        if (Test-Path $dst) {
            Remove-Item -Recurse -Force $dst
        }
        Copy-Item -Recurse -Force $src $dst
    }
}

# Clean any __pycache__ folders inside target
Get-ChildItem -Path $TargetDir -Include "__pycache__" -Recurse -Directory -ErrorAction SilentlyContinue |
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue

Write-Host "==> Installed successfully to: $TargetDir" -ForegroundColor Green
Write-Host "    Antigravity discovers global plugins automatically under ~/.gemini/config/plugins/."
