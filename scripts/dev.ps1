# Developer task runner for Windows PowerShell 5.1 (no &&, no ternary).
#
#   .\scripts\dev.ps1 api        start the FastAPI service on :8000
#   .\scripts\dev.ps1 dash       start the Next.js dashboard on :3000
#   .\scripts\dev.ps1 labeler    start the Bluesky labeler bridge on :4100
#   .\scripts\dev.ps1 seed       seed 30 demo posts into the local database
#   .\scripts\dev.ps1 test       pytest -q
#   .\scripts\dev.ps1 lint       ruff check + ruff format --check
#   .\scripts\dev.ps1 eval       python -m eval.run --gates 1 2 --scorer fake
#
# Extra arguments after the command are passed through, e.g. `.\scripts\dev.ps1 test -k router`.

[CmdletBinding()]
param(
    [Parameter(Position = 0)]
    [ValidateSet("api", "dash", "labeler", "seed", "test", "lint", "eval", "help")]
    [string]$Command = "help",

    [Parameter(Position = 1, ValueFromRemainingArguments = $true)]
    [string[]]$Rest = @()
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent (Split-Path -Parent $MyInvocation.MyCommand.Path)
Set-Location $RepoRoot

function Invoke-Step {
    param([string]$Exe, [string[]]$Arguments)
    Write-Host ("> {0} {1}" -f $Exe, ($Arguments -join " ")) -ForegroundColor Cyan
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw ("{0} exited with code {1}" -f $Exe, $LASTEXITCODE)
    }
}

function Invoke-Node {
    param([string]$Folder, [string[]]$NpmArgs)
    $target = Join-Path $RepoRoot $Folder
    if (-not (Test-Path (Join-Path $target "package.json"))) {
        throw ("{0}\package.json not found; that component has not been created yet." -f $Folder)
    }
    Push-Location $target
    try {
        if (-not (Test-Path "node_modules")) {
            Invoke-Step "npm" @("install")
        }
        Invoke-Step "npm" $NpmArgs
    }
    finally {
        Pop-Location
    }
}

switch ($Command) {
    "api" {
        Invoke-Step "hhd" (@("api") + $Rest)
    }
    "dash" {
        Invoke-Node "dashboard" (@("run", "dev") + $Rest)
    }
    "labeler" {
        Invoke-Node "labeler" (@("run", "start") + $Rest)
    }
    "seed" {
        Invoke-Step "python" (@("scripts/seed_demo.py") + $Rest)
    }
    "test" {
        Invoke-Step "python" (@("-m", "pytest", "-q") + $Rest)
    }
    "lint" {
        Invoke-Step "ruff" (@("check", "src", "tests", "eval", "scripts") + $Rest)
        Invoke-Step "ruff" @("format", "--check", "src", "tests", "eval", "scripts")
    }
    "eval" {
        if ($Rest.Count -eq 0) {
            $Rest = @("--gates", "1", "2", "--scorer", "fake")
        }
        Invoke-Step "python" (@("-m", "eval.run") + $Rest)
    }
    default {
        Get-Content $MyInvocation.MyCommand.Path | Select-Object -First 11 | ForEach-Object { $_.TrimStart("# ") }
    }
}
