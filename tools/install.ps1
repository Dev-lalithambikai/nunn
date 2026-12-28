# tools/install.ps1 - installs Nunn for you alone, without administrator rights, on
# Windows 10 and 11, 64-bit (docs/install.md). One line in PowerShell:
#
#   irm https://raw.githubusercontent.com/Dev-lalithambikai/nunn/main/tools/install.ps1 | iex
#
# It downloads the package, checks its SHA-256, puts it in %LOCALAPPDATA%\Programs\Nunn and
# adds that folder to your Path, so nunn and nunnc work in every new terminal. In an
# unpacked package, install.cmd runs it on the files next to it; uninstall.cmd removes all.
# $env:NUNN_URL: another place to download from.
param([string]$From = "", [switch]$Remove)

function Install-Nunn([string]$From, [bool]$Remove, [string]$Here) {
    $ErrorActionPreference = "Stop"
    $ProgressPreference = "SilentlyContinue"   # the bar makes PowerShell 5 downloads crawl
    $dir = Join-Path $env:LOCALAPPDATA "Programs\Nunn"
    $pack = "nunn-windows-x86-64.zip"

    # The user's Path as it is stored: %NAMES% in it must stay as they are
    function Set-UserPath([bool]$add) {
        $key = [Microsoft.Win32.Registry]::CurrentUser.CreateSubKey("Environment")
        try {
            $old = [string]$key.GetValue("Path", "", "DoNotExpandEnvironmentNames")
            $parts = @($old -split ";" | Where-Object { $_ -and $_.TrimEnd("\") -ne $dir })
            if ($add) { $parts += $dir }
            $new = $parts -join ";"
            if ($new -eq $old) { return }
            $key.SetValue("Path", $new, "ExpandString")
        } finally { $key.Close() }
        # setting any variable this way tells running programs that the variables changed
        [Environment]::SetEnvironmentVariable("NUNN_INSTALLER", "1", "User")
        [Environment]::SetEnvironmentVariable("NUNN_INSTALLER", $null, "User")
    }

    function Test-Package([string]$file, [string]$sums) {
        $name = Split-Path $file -Leaf
        $line = Get-Content $sums | Where-Object { ($_ -split "\s+")[1] -eq $name } | Select-Object -First 1
        if (-not $line) { throw "$(Split-Path $sums -Leaf) has no SHA-256 for $name" }
        # (.NET's own: Get-FileHash is missing when PowerShell 7 started this one)
        $hash = [BitConverter]::ToString([Security.Cryptography.SHA256]::Create().ComputeHash([IO.File]::ReadAllBytes($file))) -replace "-"
        if ($hash -ne ($line -split "\s+")[0]) {
            throw "$name is damaged or was changed: its SHA-256 is not the one published. Nothing was installed."
        }
    }

    if ($Remove) {
        Set-UserPath $false
        if (Test-Path (Join-Path $dir "nunnc.exe")) { Remove-Item $dir -Recurse -Force }
        Write-Host "Nunn was removed."
        return
    }
    if (-not [Environment]::Is64BitOperatingSystem) { throw "Nunn needs a 64-bit Windows" }
    if ($Here -eq $dir) { throw "Nunn is installed already (uninstall.cmd removes it)" }
    if ((Test-Path $dir) -and -not (Test-Path (Join-Path $dir "nunnc.exe"))) {
        throw "$dir is there and is not Nunn's; move it away first"
    }

    $tmp = Join-Path ([IO.Path]::GetTempPath()) ("nunn-" + [Guid]::NewGuid())
    New-Item -ItemType Directory $tmp | Out-Null
    try {
        if ($Here -and (Test-Path (Join-Path $Here "nunnc.exe")) -and -not $From) {
            $new = $Here
        } else {
            if ($From) {
                $file = (Resolve-Path $From).ProviderPath
                $sums = Join-Path (Split-Path $file) "SHA256SUMS"
                if (-not (Test-Path $sums)) { $sums = $file -replace "\.zip$", ".sha256" }
                if (-not (Test-Path $sums)) { throw "SHA256SUMS must be next to $file, so it can be checked" }
            } else {
                $url = $env:NUNN_URL
                if (-not $url) { $url = "https://github.com/Dev-lalithambikai/nunn/releases/latest/download" }
                $file = Join-Path $tmp $pack
                $sums = Join-Path $tmp "SHA256SUMS"
                Write-Host "Downloading $pack"
                [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
                try {
                    Invoke-WebRequest "$url/$pack" -OutFile $file -UseBasicParsing
                    Invoke-WebRequest "$url/SHA256SUMS" -OutFile $sums -UseBasicParsing
                } catch {
                    throw "could not download $url/$pack (is there a network, and a published release?): $($_.Exception.Message)"
                }
            }
            Test-Package $file $sums
            Add-Type -AssemblyName System.IO.Compression.FileSystem
            [IO.Compression.ZipFile]::ExtractToDirectory($file, $tmp)
            $new = Join-Path $tmp "nunn"
        }
        # it must run here before anything installed is replaced
        $version = & (Join-Path $new "nunnc.exe") --version
        if ($LASTEXITCODE -ne 0 -or -not $version) { throw "this package does not run on this Windows. Nothing was installed." }
        if (Test-Path $dir) { Remove-Item $dir -Recurse -Force }
        New-Item -ItemType Directory $dir | Out-Null
        Copy-Item (Join-Path $new "*") $dir -Recurse
        # the checked (or unpacked and started) files need no second warning
        Get-ChildItem $dir -Recurse -File | Unblock-File
    } finally {
        Remove-Item $tmp -Recurse -Force
    }
    Set-UserPath $true
    if (($env:Path -split ";") -notcontains $dir) { $env:Path += ";$dir" }
    Write-Host "$version is installed in $dir"
    Write-Host "Open a new terminal, then try it:"
    Write-Host "   nunn `"$dir\examples\hello.nn`""
}

Install-Nunn $From $Remove.IsPresent $PSScriptRoot
