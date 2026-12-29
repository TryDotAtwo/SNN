param(
    [Parameter(Mandatory)][string]$Address,
    [Parameter(Mandatory)][int]$Port,
    [Parameter(Mandatory)][string]$KnownHosts,
    [Parameter(Mandatory)][string]$Output,
    [string]$RemoteDirectory = '/root/snn-cayley'
)

$ErrorActionPreference = 'Stop'
if ($PSVersionTable.PSVersion -lt [version]'7.4') {
    throw 'PowerShell 7.4 is required for native binary redirection'
}
$options = @('-T','-o','BatchMode=yes','-o','ConnectTimeout=10','-o','ServerAliveInterval=10',
    '-o','ServerAliveCountMax=3','-o',"UserKnownHostsFile=$KnownHosts",'-p',$Port,"root@$Address")
$remote = $RemoteDirectory
$report = ssh @options "cd $remote && test -f run.exit && test `"`$(cat run.exit)`" = 0 && cat cayley-results.tar.gz.sha256"
if ($LASTEXITCODE -ne 0) { throw 'The guest has no completed result' }
$hash = (($report | Select-Object -Last 1) -split '\s+')[0]
if ($hash -notmatch '^[a-f0-9]{64}$') { throw 'The guest did not return a valid result digest' }
New-Item -ItemType Directory -Force -Path $Output | Out-Null
$archive = Join-Path $Output 'cayley-results.tar.gz'
ssh @options "cat $remote/cayley-results.tar.gz" > $archive
if ($LASTEXITCODE -ne 0) { throw 'Archive transfer failed' }
if ((Get-FileHash -LiteralPath $archive -Algorithm SHA256).Hash -ne $hash) {
    throw 'Archive digest differs from the guest digest'
}
Set-Content -LiteralPath "$archive.sha256" -Value "$hash  cayley-results.tar.gz" -Encoding ascii
tar -xzf $archive -C $Output
if ($LASTEXITCODE -ne 0) { throw 'Cannot unpack the verified result archive' }
Get-Content -LiteralPath "$Output/cayley-output/test_summary.csv"
if (Test-Path -LiteralPath "$Output/mlp-output/test_summary.csv") {
    Get-Content -LiteralPath "$Output/mlp-output/test_summary.csv"
}
