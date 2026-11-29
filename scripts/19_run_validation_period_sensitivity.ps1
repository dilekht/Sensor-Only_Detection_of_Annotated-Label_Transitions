param(
    [Parameter(Mandatory = $true)]
    [string]$DataRoot,
    [string]$BaselineExp12Json = ".\results\aras12_complete_analysis.json",
    [string]$BaselineExp13Json = ".\results\aras13_controlled_direct_vs_indirect_extratrees.json",
    [string]$OutputRoot = ".\results\validation_period_sensitivity",
    [string]$Experiment10Json = ".\results\aras10_complete_analysis.json",
    [int]$Seed = 42
)

$ErrorActionPreference = "Stop"
$python = "py"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$exp12Script = Join-Path $scriptDir "12_aras_direct_transition_detection.py"
$exp13Script = Join-Path $scriptDir "13_aras_controlled_direct_vs_indirect_extratrees.py"

foreach ($path in @($exp12Script, $exp13Script, $BaselineExp12Json, $BaselineExp13Json)) {
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
        throw "Required script or baseline report not found: $path"
    }
}
if (-not (Test-Path -LiteralPath $DataRoot -PathType Container)) {
    throw "DataRoot does not exist: $DataRoot"
}

# Fail early unless all 60 original files are present.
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
    $preview = ($missing | Select-Object -First 10) -join [Environment]::NewLine
    throw ("Validation-period sensitivity requires all 60 daily files. Missing {0} file(s). First missing paths:`n{1}" -f $missing.Count, $preview)
}

New-Item -ItemType Directory -Force -Path $OutputRoot | Out-Null

# Two non-overlapping 3-day validation windows. Training and test partitions
# remain fixed, so only the chronological validation window changes.
$windows = @(
    @{ Name = "validation_early_days_19_21"; StartDay = 19; EndDay = 21 },
    @{ Name = "validation_late_days_22_24"; StartDay = 22; EndDay = 24 }
)

foreach ($window in $windows) {
    $runRoot = Join-Path $OutputRoot $window.Name
    $exp12Out = Join-Path $runRoot "exp12"
    $exp13Out = Join-Path $runRoot "exp13"
    New-Item -ItemType Directory -Force -Path $exp12Out, $exp13Out | Out-Null
    $directJson = Join-Path $exp12Out "aras12_complete_analysis.json"

    $commonSplit = @(
        "--train-end-day", "18",
        "--validation-start-day", "$($window.StartDay)",
        "--validation-end-day", "$($window.EndDay)",
        "--test-start-day", "25",
        "--total-days", "30",
        "--seed", "$Seed"
    )

    Write-Host "=== $($window.Name): Experiment 12 direct detector ==="
    $args12 = @(
        "-3.11", $exp12Script,
        "--data-root", $DataRoot,
        "--output-dir", $exp12Out
    ) + $commonSplit
    & $python @args12
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $directJson -PathType Leaf)) {
        throw "Experiment 12 failed for $($window.Name)."
    }

    Write-Host "=== $($window.Name): Experiment 13 indirect detector ==="
    $args13 = @(
        "-3.11", $exp13Script,
        "--data-root", $DataRoot,
        "--direct-json", $directJson,
        "--output-dir", $exp13Out
    ) + $commonSplit
    if (Test-Path -LiteralPath $Experiment10Json -PathType Leaf) {
        $args13 += @("--exp10-json", $Experiment10Json)
    }
    & $python @args13
    if ($LASTEXITCODE -ne 0) {
        throw "Experiment 13 failed for $($window.Name)."
    }
}

$aggregator = Join-Path $scriptDir "20_summarize_validation_period_sensitivity.py"
$summaryOut = Join-Path $OutputRoot "summary"
New-Item -ItemType Directory -Force -Path $summaryOut | Out-Null
Write-Host "=== Aggregating validation-window sensitivity outputs ==="
& $python -3.11 $aggregator `
    --baseline-exp12 $BaselineExp12Json `
    --baseline-exp13 $BaselineExp13Json `
    --runs-root $OutputRoot `
    --output-dir $summaryOut
if ($LASTEXITCODE -ne 0) {
    throw "Validation-window sensitivity aggregation failed (exit code $LASTEXITCODE)."
}
Write-Host "Validation-period sensitivity workflow completed. Summary: $summaryOut"
