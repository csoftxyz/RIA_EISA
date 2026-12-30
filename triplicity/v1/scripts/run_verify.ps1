param(
    [string]$Python = "python"
)

$ErrorActionPreference = "Stop"
$pkg = Split-Path -Parent $PSScriptRoot
$code = Join-Path $pkg "code"
$logs = Join-Path $pkg "logs"

Set-Location -LiteralPath $code
Write-Host "Running $Python verify_routeA.py from $code"
& $Python verify_routeA.py
$exit = $LASTEXITCODE

$out = Join-Path $code "routeA_verification_output.txt"
if (Test-Path -LiteralPath $out) {
    Copy-Item -LiteralPath $out -Destination (Join-Path $logs "routeA_verification_output.txt") -Force
}
$pass = 0; $fail = 0
if (Test-Path -LiteralPath $out) {
    $txt = Get-Content -LiteralPath $out -Raw
    $pass = ([regex]::Matches($txt, "\[PASS\]")).Count
    $fail = ([regex]::Matches($txt, "\[FAIL\]")).Count
}
Write-Host "EXIT=$exit PASS=$pass FAIL=$fail"
Write-Host "Updated log: $logs\routeA_verification_output.txt"
exit $exit