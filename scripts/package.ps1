$ErrorActionPreference = 'Stop'
$PSNativeCommandUseErrorActionPreference = $true
Set-Location (Split-Path -Parent $PSScriptRoot)
$version = (cargo metadata --format-version 1 --no-deps --locked | ConvertFrom-Json).packages[0].version
$platform = if ($IsWindows) { "windows" } elseif ($IsLinux) { "linux" } else { throw "Unsupported platform" }
$ext = if ($IsWindows) { ".exe" } else { "" }
cargo build --locked --release --bins
if ($LASTEXITCODE) { throw "Cargo build failed" }

$name = "deformer-$version-$platform-x86_64-cuda"
$folder = Join-Path "dist" $name
New-Item -ItemType Directory -Force -Path $folder | Out-Null
$files = @("target/release/deformer$ext", "target/release/deformer-gui$ext", "README.md", "README.en.md", "BENCHMARK.md", "LICENSE", "NOTICE")
Copy-Item -LiteralPath $files -Destination $folder
$members = $files | ForEach-Object { Split-Path -Leaf $_ }
& "$folder/deformer$ext" --version
if ($LASTEXITCODE) { throw "CLI smoke test failed" }
if ($IsWindows) {
    $archive = "$folder.zip"
    $paths = $members | ForEach-Object { Join-Path $folder $_ }
    Compress-Archive -LiteralPath $paths -DestinationPath $archive -Force
} else {
    $archive = "$folder.tar.gz"
    tar -czf $archive -C $folder @members
    if ($LASTEXITCODE) { throw "Packaging failed" }
}
Get-FileHash -LiteralPath $archive -Algorithm SHA256
