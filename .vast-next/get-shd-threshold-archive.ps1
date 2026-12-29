param(
    [Parameter(Mandatory = $true)] [ValidatePattern('^[a-z0-9-]+\.tar\.gz$')] [string] $Name,
    [Parameter(Mandatory = $true)] [ValidatePattern('^[0-9a-fA-F]{64}$')] [string] $Hash,
    [switch] $Seed3Host
)
$ErrorActionPreference = 'Stop'
$connectionFile = if ($Seed3Host) { 'shd-threshold-seed3' } else { 'shd-threshold' }
$endpoint = Get-Content -Raw -LiteralPath ".vast-next/$connectionFile-endpoint.json" | ConvertFrom-Json
$identityOptions = @('-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=7', '-o', 'ServerAliveInterval=10',
    '-o', 'ServerAliveCountMax=3', '-o', 'StrictHostKeyChecking=accept-new',
    '-o', "UserKnownHostsFile=.vast-next/$connectionFile-known-hosts", '-o', "HostKeyAlias=vast-shd-$($endpoint.id)")
$target = 'root@' + $endpoint.host
$remote = "/root/snn-shd-threshold/$Name"
$local = Join-Path (Resolve-Path -LiteralPath 'results/shd/threshold_vast_63944528').Path $Name
$sizeText = & ssh @identityOptions -p $endpoint.port $target "stat -c %s $remote"
if ($LASTEXITCODE -ne 0 -or $sizeText -notmatch '^[0-9]+$') { throw "Cannot determine archive size for $Name" }
$total = [long] $sizeText
$chunkSize = 1048576
$partCount = [int] [Math]::Ceiling($total / $chunkSize)
$pending = "$local.pending"
$output = [IO.File]::Open($pending, [IO.FileMode]::Create, [IO.FileAccess]::Write, [IO.FileShare]::None)
try {
    for ($part = 0; $part -lt $partCount; $part++) {
        $partBytes = [Math]::Min($chunkSize, $total - $output.Position)
        $received = $false
        for ($attempt = 0; $attempt -lt 4 -and !$received; $attempt++) {
            $encoded = & ssh @identityOptions -p $endpoint.port $target (
                "dd if=$remote bs=$chunkSize skip=$part count=1 status=none | base64 -w 0")
            $status = $LASTEXITCODE
            if ($status -ne 0 -or !$encoded) { continue }
            try { $data = [Convert]::FromBase64String(($encoded -join '')) }
            catch [FormatException] { continue }
            if ($data.Length -ne $partBytes) { continue }
            $output.Write($data, 0, $data.Length)
            $received = $true
        }
        if (!$received) { throw "Could not download complete chunk $part of $Name" }
    }
} finally {
    $output.Dispose()
}
$verifiedHash = (Get-FileHash -LiteralPath $pending -Algorithm SHA256).Hash
if ($verifiedHash -ne $Hash) { throw "SHA256 mismatch for $Name" }
Move-Item -LiteralPath $pending -Destination $local -Force
tar -xzf $local -C (Split-Path -Parent $local)
if ($LASTEXITCODE -ne 0) { throw "Extraction failed for $Name" }
$verifiedHash
