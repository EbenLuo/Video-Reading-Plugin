<#
.SYNOPSIS
    Installs Video-Reading-Plugin globally into Antigravity (~/.gemini/config/plugins/video-reading-plugin).
    Supports Plan-1 Dual-Environment Architecture:
      - Default: lightweight CPU-only Python 3.13 MCP server (zero GPU dependencies, fast startup).
      - Optional (-EnableL3 / -L3Python): registers an isolated Python 3.12 + PyTorch CUDA 13.0 L3 GPU Worker
        in ~/.gemini/antigravity/plugin_data/video-reading-plugin/l3_config.json for on-demand dynamic vision.
#>
param(
    [switch]$SkipPip,
    [string]$PythonExe = "",
    [string]$TargetDir = (Join-Path $env:USERPROFILE ".gemini\config\plugins\video-reading-plugin"),
    [switch]$EnableL3,
    [switch]$SkipL3Pip,
    [string]$L3Python = "",
    [string]$DataDir = (Join-Path $env:USERPROFILE ".gemini\antigravity\plugin_data\video-reading-plugin")
)

$ErrorActionPreference = "Stop"
$SourceRoot = Split-Path -Parent $MyInvocation.MyCommand.Path

function Resolve-PluginPython {
    param([string]$Preferred)
    $candidates = @()
    if ($Preferred) { $candidates += $Preferred }
    # Scan standard Windows user Python installs (newest minor version numerically first, e.g. Python313 > Python312 > Python39)
    $localPyRoot = Join-Path $env:LOCALAPPDATA "Programs\Python"
    if (Test-Path $localPyRoot) {
        Get-ChildItem -Path $localPyRoot -Directory -Filter "Python3*" -ErrorAction SilentlyContinue |
            Sort-Object { if ($_.Name -match '^Python3(\d+)$') { [int]$Matches[1] } else { 0 } } -Descending |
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

function Test-IsVenvOrL3Ready {
    param([string]$PyPath)
    if (-not (Test-Path $PyPath)) { return $false }
    try {
        & $PyPath -c "import torch, av, transformers, mediapipe, ultralytics; assert torch.version.cuda, 'no-cuda'; from mediapipe.tasks.python.vision import HandLandmarker; from ultralytics import YOLOE" 2>$null
        if ($LASTEXITCODE -eq 0) { return $true }
    } catch {}
    return $false
}

function Test-HasCudaTorch {
    param([string]$PyPath)
    if (-not (Test-Path $PyPath)) { return $false }
    try {
        & $PyPath -c "import torch; assert torch.version.cuda, 'no-cuda'" 2>$null
        if ($LASTEXITCODE -eq 0) { return $true }
    } catch {}
    return $false
}

function Resolve-L3WorkerPython {
    param([string]$Preferred, [string]$RepoRoot, [string]$InstallTargetDir, [string]$PluginDataDir)
    if ($Preferred) {
        if (-not (Test-Path $Preferred)) {
            throw "Specified -L3Python does not exist: $Preferred"
        }
        return (Resolve-Path $Preferred).Path
    }
    # Preserve existing v2.3+ registered L3 worker on upgrade so we never duplicate a ~6 GB .venv-l3!
    if ($PluginDataDir) {
        $existingCfg = Join-Path $PluginDataDir "l3_config.json"
        if (Test-Path $existingCfg) {
            try {
                $cfgObj = Get-Content -LiteralPath $existingCfg -Raw -Encoding UTF8 | ConvertFrom-Json
                if ($cfgObj.python_exe -and (Test-Path $cfgObj.python_exe)) {
                    return (Resolve-Path $cfgObj.python_exe).Path
                }
            } catch {}
        }
    }
    $installedVenv = Join-Path $InstallTargetDir ".venv-l3\Scripts\python.exe"
    if (Test-Path $installedVenv) {
        return (Resolve-Path $installedVenv).Path
    }
    $repoVenv = Join-Path $RepoRoot ".venv-l3\Scripts\python.exe"
    if (Test-Path $repoVenv) {
        return (Resolve-Path $repoVenv).Path
    }
    $siblingVenv = Join-Path (Split-Path -Parent $RepoRoot) "Video-Reading-Plugin-L3\.venv-l3\Scripts\python.exe"
    if (Test-Path $siblingVenv) {
        return (Resolve-Path $siblingVenv).Path
    }
    $py312 = Join-Path $env:LOCALAPPDATA "Programs\Python\Python312\python.exe"
    if (Test-Path $py312) {
        return $py312
    }
    return ""
}

$ResolvedPython = Resolve-PluginPython -Preferred $PythonExe

Write-Host "==> Video-Reading-Plugin Global Installer (v2.5.0 Dual-Env Active Foveation Ready)" -ForegroundColor Cyan
Write-Host "    Source     : $SourceRoot"
Write-Host "    Target     : $TargetDir"
Write-Host "    Host Python: $ResolvedPython"

if (-not $SkipPip) {
    Write-Host "==> Installing lightweight host Python dependencies (CPU-only)..." -ForegroundColor Yellow
    & $ResolvedPython -m pip install -r (Join-Path $SourceRoot "requirements.txt")
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to install host Python dependencies (pip exit code $LASTEXITCODE)."
    }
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
    "requirements-l3.txt",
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

# Optional Plan-1 Dual-Env L3 GPU Worker Setup (Python 3.12 + PyTorch CUDA 13.0, strictly decoupled from host!)
if ($EnableL3 -or $L3Python) {
    Write-Host "==> Configuring optional L3 GPU Worker (Python 3.12 decoupled worker)..." -ForegroundColor Cyan
    $ResolvedL3 = Resolve-L3WorkerPython -Preferred $L3Python -RepoRoot $SourceRoot -InstallTargetDir $TargetDir -PluginDataDir $DataDir
    if (-not $ResolvedL3) {
        Write-Warning "Python 3.12 / .venv-l3 not found. Install Python 3.12 and pass -L3Python <path-to-.venv-l3\Scripts\python.exe>."
    } else {
        $isL3Ready = Test-IsVenvOrL3Ready -PyPath $ResolvedL3
        $shouldRegister = $true
        if (-not $isL3Ready) {
            if ($SkipL3Pip) {
                if (-not $L3Python) {
                    Write-Warning "Found bare Python ($ResolvedL3) without L3 packages and -SkipL3Pip was set; skipping l3_config.json registration."
                    $shouldRegister = $false
                }
            } else {
                $venvDir = Join-Path $TargetDir ".venv-l3"
                $venvPy = Join-Path $venvDir "Scripts\python.exe"
                $scriptsDir = Split-Path -Parent $ResolvedL3
                $existingEnvRoot = Split-Path -Parent $scriptsDir
                if (-not (Test-Path (Join-Path $existingEnvRoot "pyvenv.cfg"))) {
                    if (-not (Test-Path $venvPy)) {
                        Write-Host "    Creating isolated Python 3.12 venv at $venvDir..." -ForegroundColor Yellow
                        & $ResolvedL3 -m venv $venvDir
                        if ($LASTEXITCODE -ne 0) {
                            throw "Failed to create L3 virtual environment at $venvDir (exit code $LASTEXITCODE)."
                        }
                    }
                    $ResolvedL3 = $venvPy
                } else {
                    Write-Host "    Upgrading existing L3 virtual environment ($ResolvedL3)..." -ForegroundColor Yellow
                }
                if (-not (Test-HasCudaTorch -PyPath $ResolvedL3)) {
                    Write-Host "    Installing PyTorch CUDA 13.0 into $ResolvedL3..." -ForegroundColor Yellow
                    & $ResolvedL3 -m pip install --index-url https://download.pytorch.org/whl/cu130 torch==2.14.1+cu130 torchvision==0.29.1+cu130
                    if ($LASTEXITCODE -ne 0) {
                        throw "Failed to install PyTorch CUDA 13.0 into $ResolvedL3 (exit code $LASTEXITCODE)."
                    }
                }
                & $ResolvedL3 -m pip install -r (Join-Path $SourceRoot "requirements-l3.txt")
                if ($LASTEXITCODE -ne 0) {
                    throw "Failed to install requirements-l3.txt into $ResolvedL3 (exit code $LASTEXITCODE)."
                }
            }
        }
        if ((-not $SkipL3Pip) -and $shouldRegister) {
            Write-Host "    Ensuring v2.4/v2.5 open-world, HOI & 2.5D depth weights (optional offline-safe)..." -ForegroundColor Yellow
            $prevPythonPath = $env:PYTHONPATH
            $prevEap = $ErrorActionPreference
            try {
                $ErrorActionPreference = "Continue"
                $env:PYTHONPATH = Join-Path $TargetDir "server"
                & $ResolvedL3 -m l3.weights_fetch --include-depth
                if ($LASTEXITCODE -ne 0) {
                    Write-Warning "Optional L3 weight pre-fetch exited with code $LASTEXITCODE (offline/degraded mode remains safe)."
                }
            } catch {
                Write-Warning "Optional L3 weight pre-fetch skipped due to error: $($_.Exception.Message)"
            } finally {
                $ErrorActionPreference = $prevEap
                $global:LASTEXITCODE = 0
                if ($null -eq $prevPythonPath) {
                    Remove-Item Env:\PYTHONPATH -ErrorAction SilentlyContinue
                } else {
                    $env:PYTHONPATH = $prevPythonPath
                }
            }
        }

        if ($shouldRegister) {
            New-Item -ItemType Directory -Force -Path $DataDir | Out-Null
            $l3CfgPath = Join-Path $DataDir "l3_config.json"
            $l3Obj = [ordered]@{
                enabled = $true
                python_exe = $ResolvedL3
                note = "Plan-1 decoupled Python 3.12 L3 GPU worker (main MCP stays lightweight on Python 3.13)"
            }
            $l3Json = $l3Obj | ConvertTo-Json -Depth 5
            [System.IO.File]::WriteAllText($l3CfgPath, $l3Json, (New-Object System.Text.UTF8Encoding($false)))
            Write-Host "    Registered L3 GPU worker: $ResolvedL3" -ForegroundColor Green
            Write-Host "    Config saved to        : $l3CfgPath" -ForegroundColor Green
        }
    }
} else {
    # Zero-network auto-registration: if no valid l3_config.json exists yet in $DataDir (and user has not
    # explicitly disabled L3), detect any pre-built ready .venv-l3 and register it automatically.
    $l3CfgPath = Join-Path $DataDir "l3_config.json"
    $hasValidOrDisabledCfg = $false
    if (Test-Path $l3CfgPath) {
        try {
            $existingObj = Get-Content -LiteralPath $l3CfgPath -Raw -Encoding UTF8 | ConvertFrom-Json
            if ($existingObj.enabled -eq $false) {
                $hasValidOrDisabledCfg = $true
            } elseif ($existingObj.python_exe -and (Test-Path $existingObj.python_exe)) {
                $hasValidOrDisabledCfg = $true
            }
        } catch {}
    }
    if (-not $hasValidOrDisabledCfg) {
        $autoVenvCandidates = @(
            (Join-Path $TargetDir ".venv-l3\Scripts\python.exe"),
            (Join-Path $SourceRoot ".venv-l3\Scripts\python.exe"),
            (Join-Path (Split-Path -Parent $SourceRoot) "Video-Reading-Plugin-L3\.venv-l3\Scripts\python.exe")
        )
        foreach ($candPy in $autoVenvCandidates) {
            if ((Test-Path $candPy) -and (Test-IsVenvOrL3Ready -PyPath $candPy)) {
                $resolvedAutoL3 = (Resolve-Path $candPy).Path
                New-Item -ItemType Directory -Force -Path $DataDir | Out-Null
                $l3Obj = [ordered]@{
                    enabled = $true
                    python_exe = $resolvedAutoL3
                    note = "Auto-registered pre-built Python 3.12 L3 GPU worker (zero-network discovery)"
                }
                $l3Json = $l3Obj | ConvertTo-Json -Depth 5
                [System.IO.File]::WriteAllText($l3CfgPath, $l3Json, (New-Object System.Text.UTF8Encoding($false)))
                Write-Host "    Auto-registered existing ready L3 GPU worker: $resolvedAutoL3" -ForegroundColor Green
                break
            }
        }
    }
}

# Clean __pycache__ folders strictly under server/ (never crawl or wipe .venv-l3 bytecode caches!)
$ServerTargetDir = Join-Path $TargetDir "server"
if (Test-Path $ServerTargetDir) {
    Get-ChildItem -Path $ServerTargetDir -Include "__pycache__" -Recurse -Directory -ErrorAction SilentlyContinue |
        Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
}

Write-Host "==> Installed successfully to: $TargetDir" -ForegroundColor Green
Write-Host "    Antigravity discovers global plugins automatically under ~/.gemini/config/plugins/."
if (-not ($EnableL3 -or $L3Python)) {
    Write-Host "    Tip: Run .\install.ps1 -EnableL3 (or -L3Python <path>) to enable optional GPU L3 dynamic vision." -ForegroundColor DarkGray
}
