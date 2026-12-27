# RehberNabız (SKET-AI) — Tek Dosya Derlenmiş Windows Kurulum Sihirbazı Derleyicisi
$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$DistDir = Join-Path $ProjectRoot "dist"
$StageDir = Join-Path $DistDir "_stage"
$PayloadZip = Join-Path $DistDir "RehberNabizPayload.zip"
$OutExe = Join-Path $DistDir "RehberNabiz_Setup.exe"
$CscPath = "C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe"

if (-not (Test-Path $CscPath)) {
    throw "csc.exe bulunamadı: $CscPath"
}

if (Test-Path $StageDir) { Remove-Item -Recurse -Force $StageDir }
New-Item -ItemType Directory -Force -Path $DistDir | Out-Null
New-Item -ItemType Directory -Force -Path $StageDir | Out-Null

# Temiz kaynak dosyalarını paketle (.venv, .db, .joblib, __pycache__, dist hariç)
$ItemsToCopy = @(
    "backend",
    "frontend",
    "ml",
    "notebooks",
    "tests",
    "tubitak_2204a",
    "docs",
    "requirements.txt",
    "pyproject.toml",
    "README.md",
    "LICENSE",
    "start_app.bat",
    "RehberNabiz_Kurulum.bat"
)

foreach ($item in $ItemsToCopy) {
    $src = Join-Path $ProjectRoot $item
    if (Test-Path $src) {
        Copy-Item -Path $src -Destination (Join-Path $StageDir $item) -Recurse -Force
    }
}

# Geçici/büyük/runtime dosyalarını sahneden temizle
Get-ChildItem -Path $StageDir -Recurse -Directory | Where-Object { $_.Name -in @("__pycache__", ".pytest_cache") } | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue
Get-ChildItem -Path $StageDir -Recurse -File | Where-Object { $_.Extension -in @(".db", ".joblib", ".pyc") -or $_.Name -eq "_guide_source.html" } | Remove-Item -Force -ErrorAction SilentlyContinue

if (Test-Path $PayloadZip) { Remove-Item -Force $PayloadZip }
Add-Type -AssemblyName System.IO.Compression.FileSystem
[System.IO.Compression.ZipFile]::CreateFromDirectory($StageDir, $PayloadZip, [System.IO.Compression.CompressionLevel]::Optimal, $false)

$CsSource = Join-Path $PSScriptRoot "RehberNabizSetup.cs"
$Manifest = Join-Path $PSScriptRoot "app.manifest"
$RefDir = "C:\Windows\Microsoft.NET\Framework64\v4.0.30319"

Write-Host "Derleniyor: $OutExe ..."
& $CscPath `
    /nologo `
    /optimize+ `
    /target:winexe `
    /platform:anycpu `
    /utf8output `
    "/win32manifest:$Manifest" `
    /out:$OutExe `
    "/resource:$PayloadZip,RehberNabizPayload.zip" `
    "/reference:$RefDir\System.Windows.Forms.dll" `
    "/reference:$RefDir\System.Drawing.dll" `
    "/reference:$RefDir\System.IO.Compression.dll" `
    "/reference:$RefDir\System.IO.Compression.FileSystem.dll" `
    $CsSource

if ($LASTEXITCODE -ne 0) {
    throw "csc.exe derleme hatası (exit $LASTEXITCODE)"
}

# Geçici dosyaları temizle
Remove-Item -Recurse -Force $StageDir
Remove-Item -Force $PayloadZip

$SizeMB = [math]::Round((Get-Item $OutExe).Length / 1MB, 2)
Write-Host "COMPILE_OK | $OutExe | $SizeMB MB"
