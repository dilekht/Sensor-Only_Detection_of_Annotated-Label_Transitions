param(
    [Parameter(Mandatory = $true)]
    [string]$DataRoot,
    [string]$OutputRoot = ".\results\seed_sensitivity",
    [string]$Experiment10Json = ".\results\aras10_complete_analysis.json",
    [int[]]$Seeds = @(42, 123, 2026, 3407, 2718, 57721, 65535, 104729, 314159, 8675309)
)

$ErrorActionPreference = "Stop"
$python = "py"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$exp12Script = Join-Path $scriptDir "12_aras_direct_transition_detection.py"
$exp13Script = Join-Path $scriptDir "13_aras_controlled_direct_vs_indirect_extratrees.py"

if (-not (Test-Path -LiteralPath $DataRoot -PathType Container)) {
    throw "DataRoot does not exist: $DataRoot"
}
if (-not (Test-Path -LiteralPath $exp12Script -PathType Leaf)) {
    throw "Experiment 12 script not found: $exp12Script"
}
if (-not (Test-Path -LiteralPath $exp13Script -PathType Leaf)) {
    throw "Experiment 13 script not found: $exp13Script"
}

# Fail early rather than accidentally running on an incomplete or differently named dataset.
$missing = @()
foreach ($house in @("HouseA", "HouseB")) {
    for ($day = 1; $day -le 30; $day++) {
        $file = Join-Path (Join-Path $DataRoot $house) ("DAY_{0}.txt" -f $day)
        if (-not (Test-Path -LiteralPath $file -PathType Leaf)) {
            $missing += $file
        }
    }
}
if ($missing.Count -gt 0) {
    $preview = ($missing | Select-Object -First 8) -join [Environment]::NewLine
    throw ("The seed analysis requires all 60 daily files. Missing {0} file(s). First missing paths:`n{1}" -f $missing.Count, $preview)
}

New-Item -ItemType Directory -Force -Path $OutputRoot | Out-Null

foreach ($seed in $Seeds) {
    $seedRoot = Join-Path $OutputRoot ("seed_{0}" -f $seed)
    $exp12Out = Join-Path $seedRoot "exp12"
    $exp13Out = Join-Path $seedRoot "exp13"
    New-Item -ItemType Directory -Force -Path $exp12Out, $exp13Out | Out-Null

    $directJson = Join-Path $exp12Out "aras12_complete_analysis.json"

    Write-Host "=== Seed $seed : Experiment 12 (direct detector) ==="
    $args12 = @(
        "-3.11", $exp12Script,
        "--data-root", $DataRoot,
        "--output-dir", $exp12Out,
        "--seed", "$seed"
    )
    if (Test-Path -LiteralPath $Experiment10Json -PathType Leaf) {
        $args12 += @("--reference-json", $Experiment10Json)
    }
    & $python @args12
    if ($LASTEXITCODE -ne 0) {
        throw "Experiment 12 failed for seed $seed (exit code $LASTEXITCODE)."
    }
    if (-not (Test-Path -LiteralPath $directJson -PathType Leaf)) {
        throw "Experiment 12 did not create the expected JSON: $directJson"
    }

    Write-Host "=== Seed $seed : Experiment 13 (indirect classifier + matched comparison) ==="
    $args13 = @(
        "-3.11", $exp13Script,
        "--data-root", $DataRoot,
        "--direct-json", $directJson,
        "--output-dir", $exp13Out,
        "--seed", "$seed"
    )
    if (Test-Path -LiteralPath $Experiment10Json -PathType Leaf) {
        $args13 += @("--exp10-json", $Experiment10Json)
    }
    & $python @args13
    if ($LASTEXITCODE -ne 0) {
        throw "Experiment 13 failed for seed $seed (exit code $LASTEXITCODE)."
    }
}

Write-Host "All requested seed runs completed. Next run scripts/18_summarize_seed_sensitivity.py against: $OutputRoot"
