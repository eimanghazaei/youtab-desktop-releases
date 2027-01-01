# Windows x64. Explicit build step, never invoked on user machines at app startup.
param([Parameter(Mandatory=$true)][string]$Archive, [string]$Rustc='rustc', [string]$Linker)
$ErrorActionPreference = 'Stop'
if ((Get-FileHash -LiteralPath $Archive -Algorithm SHA256).Hash -ne '6036137F22ABE69A80F8C7C5DD09B4E4178046F8C1B750AED4FB1200C1604E5C') {
    throw 'Expected the official cua-driver-rs-v0.88.0 Windows x86_64 archive'
}
$dest = Join-Path $PSScriptRoot 'cua-driver'
if (!(Test-Path -LiteralPath $dest)) {New-Item -ItemType Directory -Path $dest | Out-Null}
if ((Get-Item -LiteralPath $dest).Attributes -band [IO.FileAttributes]::ReparsePoint) {throw 'Unsafe native target'}
Add-Type -AssemblyName System.IO.Compression.FileSystem
$zip = [IO.Compression.ZipFile]::OpenRead((Resolve-Path -LiteralPath $Archive).Path)
try {
    foreach ($name in 'LICENSE','THIRD_PARTY_NOTICES.md','cua-driver.exe','cua-driver-uia.exe') {
        $entry = $zip.GetEntry("cua-driver-rs-0.88.0-windows-x86_64/$name")
        $target = Join-Path $dest $name
        if (Test-Path -LiteralPath $target) {
            if ((Get-Item -LiteralPath $target).Attributes -band [IO.FileAttributes]::ReparsePoint) {throw 'Unsafe driver target'}
        }
        [IO.Compression.ZipFileExtensions]::ExtractToFile($entry,$target,$true)
        if ($name.EndsWith('.exe') -and (Get-AuthenticodeSignature -LiteralPath $target).Status -ne 'Valid') {
            throw "Invalid signature on $name"
        }
    }
} finally { $zip.Dispose() }
$flags = @('--crate-type','cdylib','-O','-C','panic=abort','-C','link-arg=-Wl,--no-insert-timestamp')
if ($Linker) { $flags += @('-C',"linker=$Linker") }
$lib = Join-Path $dest 'capture.dll'
if ((Test-Path -LiteralPath $lib) -and ((Get-Item -LiteralPath $lib).Attributes -band [IO.FileAttributes]::ReparsePoint)) {throw 'Unsafe capture target'}
& $Rustc @flags (Join-Path $PSScriptRoot 'capture.rs') -o $lib
if ($LASTEXITCODE -ne 0) {throw 'Failed to build capture.dll with x86_64-pc-windows-gnu'}
(Get-FileHash -LiteralPath $lib).Hash
