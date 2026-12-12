# SPDX-License-Identifier: Apache-2.0
# Native Windows PowerShell installer for kaiLLM (x86-64, CPython 3.12, CUDA 13).
#
# Usage:
#   powershell -ExecutionPolicy Bypass -File .\install.ps1
#   powershell -ExecutionPolicy Bypass -File .\install.ps1 --vllm-wheel C:\path\to\vllm-windows.whl
#   powershell -ExecutionPolicy Bypass -File .\install.ps1 --dry-run

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$Installer = Join-Path $ScriptDir "tools\install_windows.py"

function Find-Python {
    foreach ($candidate in @("python", "python3", "py")) {
        $cmd = Get-Command $candidate -ErrorAction SilentlyContinue
        if ($cmd) {
            if ($candidate -eq "py") {
                return @("py", "-3.12")
            }
            return @($cmd.Source)
        }
    }
    throw "Python 3.12+ is required to install kaiLLM on Windows. Install Python 3.12 or `uv` (https://docs.astral.sh/uv/) and re-run install.ps1."
}

$PyCmd = Find-Python
$Exe = $PyCmd[0]
$PrefixArgs = @()
if ($PyCmd.Length -gt 1) {
    $PrefixArgs = $PyCmd[1..($PyCmd.Length - 1)]
}

& $Exe @PrefixArgs $Installer @args
exit $LASTEXITCODE
