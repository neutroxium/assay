<#
.SYNOPSIS
    Assay setup for Windows: create .venv, install PyTorch and assay with the dev tools.

.DESCRIPTION
    Safe to re-run. Downloads no model weights; the first `assay` run fetches the model it needs.

.PARAMETER Cuda
    Install the CUDA 12.6 PyTorch build instead of the CPU build.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1
#>
[CmdletBinding()]
param([switch]$Cuda)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$TorchIndex = "https://download.pytorch.org/whl/cpu"
if ($Cuda) { $TorchIndex = "https://download.pytorch.org/whl/cu126" }

$Root = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $Root

function Invoke-Checked([string]$Exe, [string[]]$Arguments) {
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "failed (exit $LASTEXITCODE): $Exe $($Arguments -join ' ')" }
}

$VenvPython = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $VenvPython)) {
    $py = $null
    foreach ($c in @(@("py", "-3.12"), @("py", "-3.11"), @("python"))) {
        if (-not (Get-Command $c[0] -ErrorAction SilentlyContinue)) { continue }
        $pre = @($c | Select-Object -Skip 1)
        try {
            & $c[0] @pre -c "import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)" 2>$null
            if ($LASTEXITCODE -eq 0) { $py = $c; break }
        } catch { continue }  # e.g. the py launcher without that version writes to stderr
    }
    if (-not $py) {
        throw "Python 3.11 or newer was not found. Install it (winget install Python.Python.3.12) and re-run."
    }
    Write-Host "==> creating .venv"
    Invoke-Checked $py[0] (@($py | Select-Object -Skip 1) + @("-m", "venv", (Join-Path $Root ".venv")))
}

Write-Host "==> upgrading pip"
Invoke-Checked $VenvPython @("-m", "pip", "install", "--upgrade", "pip")
Write-Host "==> installing PyTorch from $TorchIndex"
Invoke-Checked $VenvPython @("-m", "pip", "install", "torch", "--index-url", $TorchIndex)
Write-Host "==> installing assay with the dev tools"
Invoke-Checked $VenvPython @("-m", "pip", "install", "-e", ".[dev]")

Invoke-Checked (Join-Path $Root ".venv\Scripts\assay.exe") @("--help") | Out-Null
Write-Host ""
Write-Host "Done. Activate the environment and try the offline smoke run:"
Write-Host ""
Write-Host "  .venv\Scripts\Activate.ps1"
Write-Host "  assay --help"
Write-Host "  assay audit `"L0 N3 +1.0`" --tiny"
