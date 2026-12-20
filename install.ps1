<#
.SYNOPSIS
    Installs Video-Reading-Plugin globally into Antigravity (~/.gemini/config/plugins/video-reading-plugin).
#>
param(
    [switch]$SkipPip,
    [string]$PythonExe = "",
    [string]$TargetDir = (Join-Path $env:USERPROFILE ".gemini\config\plugins\video-reading-plugin")
)

$ErrorActionPreference = "Stop"
$SourceRoot = Split-Path -Parent $MyInvocation.MyCommand.Path

function Resolve-PluginPython {
    param([string]$Preferred)
    $candidates = @()
    if ($Preferred) { $candidates += $Preferred }
    # Scan standard Windows user Python installs (newest minor version first)
    $localPyRoot = Join-Path $env:LOCALAPPDATA "Programs\Python"
    if (Test-Path $localPyRoot) {
        Get-ChildItem -Path $localPyRoot -Directory -Filter "Python3*" -ErrorAction SilentlyContinue |
            Sort-Object Name -Descending |
            ForEach-Object {
                $exe = Join-Path $_.FullName "python.exe"
                if (Test-Path $exe) { $candidates += $exe }
            }
    }
    $pathPy = (Get-Command python -ErrorAction SilentlyContinue)
    if ($pathPy) { $candidates += $pathPy.Source }

    $unique = $candidates | Select-Object -Unique
    # Prefer the first Python executable that already has `mcp` installed
    foreach ($py in $unique) {
        try {
            & $py -c "import mcp" 2>$null
            if ($LASTEXITCODE -eq 0) { return $py }
        } catch {}
    }
    if ($unique.Count -gt 0) { return $unique[0] }
    return "python"
}

$ResolvedPython = Resolve-PluginPython -Preferred $PythonExe

Write-Host "==> Video-Reading-Plugin Global Installer" -ForegroundColor Cyan
Write-Host "    Source : $SourceRoot"
Write-Host "    Target : $TargetDir"
Write-Host "    Python : $ResolvedPython"

if (-not $SkipPip) {
    Write-Host "==> Installing Python dependencies..." -ForegroundColor Yellow
    & $ResolvedPython -m pip install -r (Join-Path $SourceRoot "requirements.txt")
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

# Pin the resolved Python executable (with `mcp` deps installed) in the installed mcp_config.json
# so Windows multi-Python PATH ordering (e.g. Python312 before Python313) never breaks MCP startup.
$InstalledMcpConfig = Join-Path $TargetDir "mcp_config.json"
if ((Test-Path $InstalledMcpConfig) -and ($ResolvedPython -ne "python")) {
    $cfg = Get-Content -LiteralPath $InstalledMcpConfig -Raw -Encoding UTF8 | ConvertFrom-Json
    if ($cfg.mcpServers.'video-reading-server') {
        $cfg.mcpServers.'video-reading-server'.command = $ResolvedPython
        $jsonOut = $cfg | ConvertTo-Json -Depth 10
        [System.IO.File]::WriteAllText($InstalledMcpConfig, $jsonOut, (New-Object System.Text.UTF8Encoding($false)))
    }
}

# Clean any __pycache__ folders inside target
Get-ChildItem -Path $TargetDir -Include "__pycache__" -Recurse -Directory -ErrorAction SilentlyContinue |
    Remove-Item -Recurse -Force -ErrorAction SilentlyContinue

Write-Host "==> Installed successfully to: $TargetDir" -ForegroundColor Green
Write-Host "    Antigravity discovers global plugins automatically under ~/.gemini/config/plugins/."
