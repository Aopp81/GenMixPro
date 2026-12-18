# GenMix Pro — One-Click Windows Installer Builder (PyInstaller + Inno Setup 6)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot

Write-Host "1. Building standalone GenMixPro.exe bundle..." -ForegroundColor Cyan
python -m PyInstaller --noconfirm --clean --distpath "$Root\dist" --workpath "$Root\build" "$PSScriptRoot\genmix_pro.spec"
if ($LASTEXITCODE -ne 0) { throw "PyInstaller build failed." }

Write-Host "2. Running standalone smoke test & --yue2-worker IPC check..." -ForegroundColor Cyan
$proc = Start-Process -FilePath "$Root\dist\GenMixPro\GenMixPro.exe" -ArgumentList "--smoke-test" -PassThru
$null = $proc.Handle
if (-not $proc.WaitForExit(45000)) {
    $proc.Kill()
    throw "GenMixPro.exe smoke test timed out after 45s."
}
$proc.WaitForExit()
if ($proc.ExitCode -ne 0) { throw "GenMixPro.exe smoke test failed with exit code $($proc.ExitCode)." }

$prevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
try {
    $ipcOut = & "$Root\dist\GenMixPro\GenMixPro.exe" --yue2-worker "__nonexistent_job__.json" 2>&1 | Out-String
} finally {
    $ErrorActionPreference = $prevEap
}
if ($ipcOut -notmatch "YUE2_IPC:") { throw "Frozen --yue2-worker IPC check failed. Output: $ipcOut" }

Write-Host "3. Compiling Windows Setup.exe with Inno Setup 6..." -ForegroundColor Cyan
$iscc = @(
    "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe",
    "C:\Program Files (x86)\Inno Setup 6\ISCC.exe",
    "C:\Program Files\Inno Setup 6\ISCC.exe"
) | Where-Object { Test-Path $_ } | Select-Object -First 1

if (-not $iscc) { throw "Inno Setup 6 (ISCC.exe) not found." }
& $iscc "$PSScriptRoot\installer.iss"
if ($LASTEXITCODE -ne 0) { throw "Inno Setup compilation failed." }

Write-Host "Done! Installer ready in: $Root\release\" -ForegroundColor Green
