param(
    [string]$Output = "results/overnight",
    [int]$Workers = 2,
    [switch]$Resume,
    [switch]$RetryFailed,
    [switch]$PrepareOnly,
    [switch]$AnalyzeOnly,
    [switch]$Smoke,
    [switch]$StrictReadiness
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $PSScriptRoot
$projectPython = Join-Path $projectRoot ".venv/Scripts/python.exe"
if (-not (Test-Path -LiteralPath $projectPython)) {
    throw "Project Python environment missing. Follow README setup first: $projectPython"
}
$runnerArguments = @("-u", "-m", "rltv.overnight", "--output", $Output, "--workers", "$Workers")
foreach ($option in @(
    @($Resume, "--resume"), @($RetryFailed, "--retry-failed"),
    @($PrepareOnly, "--prepare-only"), @($AnalyzeOnly, "--analyze-only"),
    @($Smoke, "--smoke"), @($StrictReadiness, "--strict-readiness")
)) {
    if ($option[0]) { $runnerArguments += $option[1] }
}
Push-Location -LiteralPath $projectRoot
try {
    & $projectPython @runnerArguments
    if ($LASTEXITCODE -ne 0) {
        throw "Overnight runner exited with code $LASTEXITCODE. Check the batch status and analysis report."
    }
}
finally { Pop-Location }
