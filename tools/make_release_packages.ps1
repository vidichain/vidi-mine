# Build the Windows release package (MSI) for the VIDI miner.
#
# Produces build/release/vidi-mine-<version>-x64.msi from a CUDA-enabled
# release build of crates/vidi-mine. Requires on PATH: cargo, rustc, nvcc
# (>= 12.8 so sm_120 is covered; the kernels-cuda build script wires
# vcvars64 itself), wix 5 (dotnet tool) plus the WixToolset.UI.wixext
# extension; and the sibling checkouts beside this repository
# (vidi-kernels, vidi-node — see README), since the miner depends on them
# via relative paths.
#
# Files are staged under build/pkg-win and the MSI lands under
# build/release/. The build/ tree is git-ignored.
param(
    # Dedicated build dir: NEVER point this at a target dir whose miner
    # binary a live miner may be executing - Windows locks running
    # executables (cargo fails to relink), and silently overwriting a
    # fleet exe in place is a hazard even when it succeeds.
    [string]$CargoTargetDir = "target-relpkg"
)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot   # tools/ -> repo root

Push-Location $root
try {
    # 1. version straight from the crate manifest
    $meta = cargo metadata --no-deps --format-version 1 | ConvertFrom-Json
    $version = ($meta.packages | Where-Object { $_.name -eq "vidi-mine" }).version
    if (-not $version) { throw "vidi-mine package not found in cargo metadata" }

    # 2. CUDA-enabled release build (sm_86/sm_89/sm_120 SASS embedded via build.rs)
    $env:CARGO_TARGET_DIR = Join-Path $root $CargoTargetDir
    cargo build --release --features cuda -p vidi-mine
    if ($LASTEXITCODE -ne 0) { throw "cargo build failed with exit $LASTEXITCODE" }
    $exe = Join-Path $env:CARGO_TARGET_DIR "release\mine_8b_net.exe"

    # 3. staging tree
    $staging = Join-Path $root "build\pkg-win"
    New-Item -ItemType Directory -Force $staging | Out-Null
    Copy-Item $exe (Join-Path $staging "mine_8b_net.exe") -Force
    foreach ($f in @("README.md", "LICENSE", "NOTICE")) {
        Copy-Item (Join-Path $root $f) (Join-Path $staging $f) -Force
    }

    # 4. build provenance record shipped inside the package
    $gitSha = git rev-parse HEAD
    $rustcV = rustc --version
    $nvccV = (nvcc --version | Select-Object -Last 1)
    $built = Get-Date -Format "yyyy-MM-ddTHH:mm:sszzz"
    @"
VIDI miner release package (Windows)
version: $version
git commit: $gitSha
built: $built
host: windows/amd64, msi
rustc: $rustcV
nvcc: $nvccV
backends: wgsl (reference) + cuda (performance; sm_86/sm_89/sm_120 SASS embedded, other compute capabilities fail closed)
weights: NOT bundled - fetch and verify them with vidi-models (SHA256SUMS) before mining
"@ | Set-Content -Encoding utf8NoBOM (Join-Path $staging "BUILD-INFO.txt")

    # 5. compile the installer database
    $release = Join-Path $root "build\release"
    New-Item -ItemType Directory -Force $release | Out-Null
    $msi = Join-Path $release ("vidi-mine-$version-x64.msi")
    wix build -arch x64 `
        -d "Version=$version" `
        -d "StagingDir=$staging" `
        -ext WixToolset.UI.wixext `
        -o $msi (Join-Path $root "packaging\msi\Package.wxs")
    if ($LASTEXITCODE -ne 0) { throw "wix build failed with exit $LASTEXITCODE" }
    Write-Host "OK $msi"
} finally {
    Pop-Location
}
