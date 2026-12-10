[CmdletBinding()]
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateSet("backend", "edge")]
    [string]$Component,

    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$Arguments
)

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$python = Join-Path $root "backend\.venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw "ECHO Python environment not found: $python"
}

$env:PYTHONNOUSERSITE = "1"
Remove-Item Env:PYTHONHOME -ErrorAction SilentlyContinue
Remove-Item Env:PYTHONPATH -ErrorAction SilentlyContinue

& $python -c "import sys; print('ECHO Python:', sys.executable); assert sys.prefix != sys.base_prefix, 'Expected a virtual environment'"
if ($LASTEXITCODE -ne 0) {
    throw "ECHO virtual-environment check failed."
}

if ($Component -eq "backend") {
    Push-Location (Join-Path $root "backend")
    try {
        & $python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 @Arguments
        exit $LASTEXITCODE
    }
    finally {
        Pop-Location
    }
}

Push-Location (Join-Path $root "edge")
try {
    $edgeArgs = @("edge_agent.py") + $Arguments
    & $python @edgeArgs
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
